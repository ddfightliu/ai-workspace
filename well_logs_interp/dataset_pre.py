"""
测井数据预处理脚本 —— 构建多任务（岩性分类 + 物性回归）时序训练数据集
功能流程：
  1. 批量读取 LAS 测井文件
  2. 统一深度重采样（0.125m）与中值滤波去噪
  3. 匹配岩心化验标签（LITHO / PHI / K / TOC / SO），缺失标签用掩码 mask 标识
  4. 清洗异常值、剔除扩径井段
  5. 构造衍生特征：比值特征 + 一阶梯度 + 泥质含量 Vsh
  6. 按井划分训练/验证/测试集（避免数据泄露）
  7. 仅用训练集拟合标准化器（StandardScaler），再对全量标准化
  8. 滑动窗口生成时序样本，输出 npz 压缩文件供深度学习训练使用
"""
import os
import lasio                                    # LAS 格式测井文件读取库
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter         # 中值滤波，去除测井曲线毛刺
from sklearn.preprocessing import StandardScaler # 特征零均值单位方差标准化

# ====================== 1. 全局配置参数（按需修改工区参数） ======================
# 基础设置
LAS_FOLDER = r"./las_data"            # LAS 测井文件存放目录
CORE_CSV_PATH = r"./core_label.csv"   # 岩心化验标签表（列：WELL, DEPTH, LITHO, PHI, K, TOC, SO）
SAVE_DIR = r"./dataset_output"        # 最终 npz 数据集输出目录
os.makedirs(SAVE_DIR, exist_ok=True)  # 自动创建输出目录

# 深度重采样标准步长：将所有井统一到 0.125m 等间隔采样
STD_STEP = 0.125

# 时序滑窗参数：窗口长度 32 点 × 0.125m = 4m 地层；滑窗步长 4 点 = 0.5m
WINDOW_LEN = 32
STRIDE = 4

# 输入基础测井曲线（GR=自然伽马, SP=自然电位, AC=声波时差, CNL=中子孔隙度,
# DEN=密度, RT=深电阻率, RXO=冲洗带电阻率, CAL=井径, PE=光电吸收截面）
base_logs = ["GR", "SP", "AC", "CNL", "DEN", "RT", "RXO", "CAL", "PE"]

# 回归任务标签：PHI=孔隙度, K=渗透率, TOC=总有机碳, SO=含油饱和度
reg_targets = ["PHI", "K", "TOC", "SO"]

# 分类任务标签：LITHO=岩性类别（如 0=砂岩, 1=泥岩 等）
cls_target = "LITHO"

# ====================== 2. 工具函数库 ======================
def resample_well(df, std_step=0.125):
    """
    将测井曲线按线性插值重采样到等间距深度
    由于不同井的原始采样间隔可能不一致，重采样保证后续滑窗统一处理
    """
    depth_min = df["Depth"].min()
    depth_max = df["Depth"].max()
    new_depth = np.arange(depth_min, depth_max + std_step, std_step)  # 新的等间隔深度序列
    new_df = pd.DataFrame({"Depth": new_depth})
    for col in df.columns:
        if col == "Depth":
            continue
        new_df[col] = np.interp(new_depth, df["Depth"], df[col])       # 线性插值
    return new_df


def median_smooth(signal, win=5):
    """
    中值滤波 —— 对每条测井曲线去除尖峰毛刺
    相较均值滤波，中值滤波更好地保留地层岩性突变边界
    """
    return median_filter(signal, size=win)


def calc_vsh(gr, gr_min, gr_max):
    """
    伽马法计算泥质含量 Vsh（Larionov 公式，适用于中生代及以上地层）
    原理：泥岩 GR 高，砂岩 GR 低，利用区间归一化后再做非线性修正
    """
    igr = (gr - gr_min) / (gr_max - gr_min)          # 归一化伽马指数 0~1
    igr = np.clip(igr, 0, 1)                         # 防止出现越界值
    vsh = (igr ** 2) / (3 - 2 * igr)                 # Larionov 公式（非线性修正）
    return vsh


def build_sliding_window(df, window_len, stride):
    """
    滑动窗口生成时序样本 —— 利用窗口内上下文曲线预测窗口中点的标签
    输入 df 列顺序：[基础特征, 衍生特征, LITHO, PHI, K, TOC, SO, mask_PH... mask_LITHO]
    输出：
        X      shape = [N, window_len, feat_num]     float32 —— 窗口内的多维曲线
        y_litho shape = [N]                           int64   —— 窗口中点的岩性类别
        y_reg   shape = [N, 4]                        float32 —— 窗口中点的 4 个回归标签
        mask    shape = [N, 5]                        float32 —— 各标签是否有观测值（1=有, 0=无）
    """
    data = df.values
    n_samp = len(data)
    X_list = []
    y_litho_list = []
    y_reg_list = []
    mask_list = []
    feat_num = len(base_logs + deriv_feats)          # 特征总维数

    for i in range(0, n_samp - window_len + 1, stride):
        win = data[i:i+window_len, :feat_num]        # 窗口内多维特征
        mid_idx = i + window_len // 2                # 取窗口中点作为预测位置（避免偏移）
        litho = data[mid_idx, feat_num]              # 岩性分类标签
        reg = data[mid_idx, feat_num+1:feat_num+5]   # 4 个回归标签
        mask = data[mid_idx, feat_num+5:]            # 5 个掩码（PHI/K/TOC/SO/LITHO）
        X_list.append(win)
        y_litho_list.append(litho)
        y_reg_list.append(reg)
        mask_list.append(mask)
    X = np.array(X_list, dtype=np.float32)
    y_litho = np.array(y_litho_list, dtype=np.int64)
    y_reg = np.array(y_reg_list, dtype=np.float32)
    mask = np.array(mask_list, dtype=np.float32)
    return X, y_litho, y_reg, mask

# ====================== 3. 读取所有 LAS 井数据 ======================
# 批量读取目录下所有 .las 文件，统一列名，缺失任一基础曲线的井直接丢弃
well_dict = {}
las_files = [f for f in os.listdir(LAS_FOLDER) if f.lower().endswith(".las")]
for fname in las_files:
    well_name = fname.replace(".las", "")
    las = lasio.read(os.path.join(LAS_FOLDER, fname))  # 读取 LAS 文件对象
    df = las.df.reset_index()                           # 转为 DataFrame，DEPT(深度)从索引变列
    df.columns = [c.upper() for c in df.columns]        # 列名全部转大写，避免大小写不一致
    df = df.rename(columns={"DEPT": "Depth"})           # 统一深度列名为 Depth

    # 检查是否包含所有基础曲线，缺失任一基础曲线的井直接丢弃（保证输入特征完整）
    have_all = all(c in df.columns for c in base_logs)
    if not have_all:
        print(f"井 {well_name} 缺失基础曲线，跳过")
        continue
    df = df[["Depth"] + base_logs].copy()               # 只保留需要的列
    df = resample_well(df, STD_STEP)                    # 统一深度采样间隔
    for log in base_logs:
        df[log] = median_smooth(df[log].values)         # 对每条曲线做中值滤波
    well_dict[well_name] = df
print(f"成功读取 {len(well_dict)} 口井")

# ====================== 4. 读取岩心标签并匹配深度 ======================
# 岩心标签通常稀疏（仅取芯层段有化验值），通过深度最近邻挂接到测井曲线上
# mask_* = 1 表示该深度有真实岩心标签，= 0 表示无标签（训练时损失函数忽略）
core_df = pd.read_csv(CORE_CSV_PATH)
core_df.columns = [c.upper() for c in core_df.columns]

for wname, wdf in well_dict.items():
    w_core = core_df[core_df["WELL"] == wname].copy()   # 取当前井的岩心记录
    # 初始化标签列为 NaN，掩码列为 0（默认无观测值）
    wdf[cls_target] = np.nan
    for rt in reg_targets:
        wdf[rt] = np.nan
        wdf[f"mask_{rt}"] = 0.0
    wdf["mask_LITHO"] = 0.0

    # 深度最近邻匹配：容差 0.2m 以内才认为是同一层点（避免深度系统误差误配）
    for _, row in w_core.iterrows():
        d_core = row["DEPTH"]
        diff = np.abs(wdf["Depth"] - d_core)
        match_idx = diff.idxmin()                       # 距离最近的测井深度索引
        if diff.loc[match_idx] < 0.2:
            wdf.loc[match_idx, cls_target] = row[cls_target]
            wdf.loc[match_idx, "mask_LITHO"] = 1.0
            for rt in reg_targets:
                val = row[rt]
                if not np.isnan(val):                   # 仅当岩心有非空化验值时写入
                    wdf.loc[match_idx, rt] = val
                    wdf.loc[match_idx, f"mask_{rt}"] = 1.0
    well_dict[wname] = wdf

# ====================== 5. 清洗无效层段、异常值 ======================
# 对每口井做物理约束清洗，剔除扩径、仪器失效、录入错误等异常层段
cleaned_wells = {}
for wname, wdf in well_dict.items():
    drill_size = 20                                     # 假设钻头 20cm（实际按钻井报告修改）
    wdf = wdf[wdf["CAL"] <= drill_size * 1.2]           # 井径 > 钻头×1.2 的扩径层段丢弃
    wdf = wdf[(wdf["RT"] > 0.01) & (wdf["RT"] < 20000)] # 电阻率异常截断：剔除仪器零值/饱和值
    wdf = wdf[(wdf["PHI"] < 40) | wdf["PHI"].isna()]    # 孔隙度>40% 视为异常（同时保留未标注点）
    wdf = wdf[(wdf["TOC"] < 30) | wdf["TOC"].isna()]    # TOC>30% 视为异常
    wdf = wdf[(wdf["SO"] >= 0) & (wdf["SO"] <= 1) | wdf["SO"].isna()]  # 含油饱和度应在 [0,1]
    if len(wdf) < 100:                                  # 清洗后数据过少的井丢弃
        print(f"{wname} 清洗后数据过少，丢弃")
        continue
    cleaned_wells[wname] = wdf
well_dict = cleaned_wells

# ====================== 6. 批量构造衍生特征 ======================
# 对每口井补充衍生特征，增强模型表达能力：
#   (a) 物理比值/差值：RT_DEN, CNL_AC, DN_CNL 用于识别流体性质与岩性
#   (b) 一阶梯度：各基础曲线沿深度的变化率，捕捉层边界突变
#   (c) 泥质含量 Vsh：由 GR 曲线 Larionov 公式计算，经验证对岩性分类强相关
deriv_feats = []
all_well_data = []
for wname, wdf in well_dict.items():
    wdf["RT_DEN"] = wdf["RT"] / (wdf["DEN"] + 1e-6)    # 电阻率/密度（区分油水层）
    wdf["CNL_AC"] = wdf["CNL"] - wdf["AC"]             # 中子-声波时差（识别气层）
    wdf["DN_CNL"] = wdf["DEN"] - wdf["CNL"]            # 密度-中子（识别岩性）
    deriv_feats += ["RT_DEN", "CNL_AC", "DN_CNL"]

    for log in base_logs:                              # 各基础曲线的一阶梯度
        grad = np.gradient(wdf[log].values)
        wdf[f"{log}_GRAD"] = grad
        deriv_feats.append(f"{log}_GRAD")

    gr_min, gr_max = wdf["GR"].quantile([0.05, 0.95]).values  # 取 5%/95% 分位做稳健归一化
    wdf["VSH"] = calc_vsh(wdf["GR"], gr_min, gr_max)   # 泥质含量
    deriv_feats.append("VSH")

    all_feats = base_logs + deriv_feats
    mask_cols = [f"mask_{t}" for t in reg_targets] + ["mask_LITHO"]
    label_cols = [cls_target] + reg_targets
    full_df = wdf[all_feats + label_cols + mask_cols].copy()  # 按固定顺序拼列
    all_well_data.append((wname, full_df))

# ====================== 7. 按井划分训练/验证/测试集（避免数据泄露） ======================
# 关键设计：以"井"为单位随机划分，而非按深度点随机，避免同一口井的上下文在训练/测试中同时出现
# 划分比例：训练 70% / 验证 15% / 测试 15%；固定随机种子 42 保证实验可复现
import random
well_names = [w[0] for w in all_well_data]
random.seed(42)
random.shuffle(well_names)
n_total = len(well_names)
n_train = int(n_total * 0.7)
n_val = int(n_total * 0.15)
train_wells = well_names[:n_train]
val_wells = well_names[n_train:n_train + n_val]
test_wells = well_names[n_train + n_val:]
print(f"训练井:{train_wells}\n验证井:{val_wells}\n测试井:{test_wells}")

# 按井名分离子集 DataFrame 列表
train_raw = [d for w, d in all_well_data if w in train_wells]
val_raw = [d for w, d in all_well_data if w in val_wells]
test_raw = [d for w, d in all_well_data if w in test_wells]

# ====================== 8. 仅用训练集拟合标准化器 ======================
# 严格避免数据泄露：标准化器 (均值/方差) 仅使用训练集统计量
# 验证/测试集使用同一套标准化器进行 transform，不参与 fit
scaler = StandardScaler()
train_feat_all = []
for df in train_raw:
    feat_mat = df[base_logs + deriv_feats].values
    train_feat_all.append(feat_mat)
train_feat_all = np.vstack(train_feat_all)  # 所有训练井的特征矩阵堆叠
scaler.fit(train_feat_all)


def scale_df(df):
    """标准化特征列，标签与掩码列保持不动"""
    feat = df[base_logs + deriv_feats].values
    feat_scaled = scaler.transform(feat)
    df_scaled = df.copy()
    df_scaled[base_logs + deriv_feats] = feat_scaled
    return df_scaled


# ====================== 9. 滑窗生成时序样本并保存 npz ======================
def build_dataset(raw_df_list):
    """对一组井 DataFrame 依次标准化 → 滑窗 → 拼接成 Numpy 数组"""
    X_all, y_litho_all, y_reg_all, mask_all = [], [], [], []
    for df in raw_df_list:
        df_s = scale_df(df)
        X, y_l, y_r, m = build_sliding_window(df_s, WINDOW_LEN, STRIDE)
        X_all.append(X)
        y_litho_all.append(y_l)
        y_reg_all.append(y_r)
        mask_all.append(m)
    X = np.concatenate(X_all, axis=0)
    y_litho = np.concatenate(y_litho_all, axis=0)
    y_reg = np.concatenate(y_reg_all, axis=0)
    mask = np.concatenate(mask_all, axis=0)
    return X, y_litho, y_reg, mask


# 生成训练/验证/测试三组时序数据集
X_train, y_l_train, y_r_train, mask_train = build_dataset(train_raw)
X_val, y_l_val, y_r_val, mask_val = build_dataset(val_raw)
X_test, y_l_test, y_r_test, mask_test = build_dataset(test_raw)

# 以 npz 压缩格式保存，后续训练脚本直接 np.load 读取
np.savez_compressed(os.path.join(SAVE_DIR, "train.npz"),
                    X=X_train, y_litho=y_l_train, y_reg=y_r_train, mask=mask_train)
np.savez_compressed(os.path.join(SAVE_DIR, "val.npz"),
                    X=X_val, y_litho=y_l_val, y_reg=y_r_val, mask=mask_val)
np.savez_compressed(os.path.join(SAVE_DIR, "test.npz"),
                    X=X_test, y_litho=y_l_test, y_reg=y_r_test, mask=mask_test)

print("数据集保存完成！")
print(f"训练集样本数：{X_train.shape[0]}")
print(f"验证集样本数：{X_val.shape[0]}")
print(f"测试集样本数：{X_test.shape[0]}")
print(f"单样本尺寸 [窗口长度, 特征数] = {X_train.shape[1:]}")