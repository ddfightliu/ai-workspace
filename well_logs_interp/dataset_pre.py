import os
import lasio
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
# 0. 准备数据  ============================
# 连接A2数据库

# ====================== 1. 全局配置参数（按需修改工区参数） ======================
# 基础设置
LAS_FOLDER = r"./las_data"       # LAS文件存放目录
CORE_CSV_PATH = r"./core_label.csv" # 岩心化验标签表
SAVE_DIR = r"./dataset_output"
os.makedirs(SAVE_DIR, exist_ok=True)

# 深度重采样标准步长
STD_STEP = 0.125
# 时序滑窗参数
WINDOW_LEN = 32    # 窗口点数 32*0.125=4m地层
STRIDE = 4
# 输入基础测井曲线，PE代表
base_logs = ["GR", "SP", "AC", "CNL", "DEN", "RT", "RXO", "CAL", "PE"]
# 回归标签列
reg_targets = ["PHI", "K", "TOC", "SO"]
# 分类标签
cls_target = "LITHO"

# ====================== 2. 工具函数库 ======================
def resample_well(df, std_step=0.125):
    """统一重采样到标准深度间隔"""
    depth_min = df["Depth"].min()
    depth_max = df["Depth"].max()
    new_depth = np.arange(depth_min, depth_max + std_step, std_step)
    new_df = pd.DataFrame({"Depth": new_depth})
    for col in df.columns:
        if col == "Depth":
            continue
        new_df[col] = np.interp(new_depth, df["Depth"], df[col])
    return new_df

def median_smooth(signal, win=5):
    """中值滤波去毛刺"""
    return median_filter(signal, size=win)

def calc_vsh(gr, gr_min, gr_max):
    """伽马法计算泥质含量"""
    igr = (gr - gr_min) / (gr_max - gr_min)
    igr = np.clip(igr, 0, 1)
    vsh = (igr ** 2) / (3 - 2 * igr)
    return vsh

def build_sliding_window(df, window_len, stride):
    """生成时序窗口样本，预测窗口中点标签"""
    data = df.values
    n_samp = len(data)
    X_list = []
    y_litho_list = []
    y_reg_list = []
    mask_list = []
    feat_num = len(base_logs + deriv_feats)

    for i in range(0, n_samp - window_len + 1, stride):
        win = data[i:i+window_len, :feat_num]
        mid_idx = i + window_len // 2
        litho = data[mid_idx, feat_num]
        reg = data[mid_idx, feat_num+1:feat_num+5]
        mask = data[mid_idx, feat_num+5:]
        X_list.append(win)
        y_litho_list.append(litho)
        y_reg_list.append(reg)
        mask_list.append(mask)
    X = np.array(X_list, dtype=np.float32)
    y_litho = np.array(y_litho_list, dtype=np.int64)
    y_reg = np.array(y_reg_list, dtype=np.float32)
    mask = np.array(mask_list, dtype=np.float32)
    return X, y_litho, y_reg, mask

# ====================== 3. 读取所有LAS井数据 ======================
well_dict = {}
las_files = [f for f in os.listdir(LAS_FOLDER) if f.lower().endswith(".las")]
for fname in las_files:
    well_name = fname.replace(".las", "")
    las = lasio.read(os.path.join(LAS_FOLDER, fname))
    df = las.df.reset_index()
    df.columns = [c.upper() for c in df.columns]
    df = df.rename(columns={"DEPT":"Depth"})
    # 只保留基础曲线，缺失曲线整井丢弃
    have_all = all(c in df.columns for c in base_logs)
    if not have_all:
        print(f"井 {well_name} 缺失基础曲线，跳过")
        continue
    df = df[["Depth"] + base_logs].copy()
    # 重采样统一深度
    df = resample_well(df, STD_STEP)
    # 平滑滤波
    for log in base_logs:
        df[log] = median_smooth(df[log].values)
    well_dict[well_name] = df
print(f"成功读取 {len(well_dict)} 口井")

# ====================== 4. 读取岩心标签并匹配深度 ======================
core_df = pd.read_csv(CORE_CSV_PATH)
core_df.columns = [c.upper() for c in core_df.columns]
# 循环每口井匹配标签
for wname, wdf in well_dict.items():
    w_core = core_df[core_df["WELL"] == wname].copy()
    # 初始化标签与掩码
    wdf[cls_target] = np.nan
    for rt in reg_targets:
        wdf[rt] = np.nan
        wdf[f"mask_{rt}"] = 0.0
    wdf["mask_LITHO"] = 0.0
    # 深度匹配（误差<0.2m赋值）
    for _, row in w_core.iterrows():
        d_core = row["DEPTH"]
        diff = np.abs(wdf["Depth"] - d_core)
        match_idx = diff.idxmin()
        if diff.loc[match_idx] < 0.2:
            wdf.loc[match_idx, cls_target] = row[cls_target]
            wdf.loc[match_idx, "mask_LITHO"] = 1.0
            for rt in reg_targets:
                val = row[rt]
                if not np.isnan(val):
                    wdf.loc[match_idx, rt] = val
                    wdf.loc[match_idx, f"mask_{rt}"] = 1.0
    well_dict[wname] = wdf

# ====================== 5. 清洗无效层段、异常值 ======================
cleaned_wells = {}
for wname, wdf in well_dict.items():
    # 1. 井径扩径剔除：CAL>钻头1.2倍，示例钻头20cm，按需修改
    drill_size = 20
    wdf = wdf[wdf["CAL"] <= drill_size * 1.2]
    # 2. 电阻率异常截断
    wdf = wdf[(wdf["RT"] > 0.01) & (wdf["RT"] < 20000)]
    # 3. 回归标签异常过滤
    wdf = wdf[(wdf["PHI"] < 40) | wdf["PHI"].isna()]
    wdf = wdf[(wdf["TOC"] < 30) | wdf["TOC"].isna()]
    wdf = wdf[(wdf["SO"] >= 0) & (wdf["SO"] <= 1) | wdf["SO"].isna()]
    if len(wdf) < 100:
        print(f"{wname} 清洗后数据过少，丢弃")
        continue
    cleaned_wells[wname] = wdf
well_dict = cleaned_wells

# ====================== 6. 批量构造衍生特征 ======================
deriv_feats = []
all_well_data = []
for wname, wdf in well_dict.items():
    # 比值特征
    wdf["RT_DEN"] = wdf["RT"] / (wdf["DEN"] + 1e-6)
    wdf["CNL_AC"] = wdf["CNL"] - wdf["AC"]
    wdf["DN_CNL"] = wdf["DEN"] - wdf["CNL"]
    deriv_feats += ["RT_DEN", "CNL_AC", "DN_CNL"]
    # 一阶梯度
    for log in base_logs:
        grad = np.gradient(wdf[log].values)
        wdf[f"{log}_GRAD"] = grad
        deriv_feats.append(f"{log}_GRAD")
    # 泥质含量Vsh
    gr_min, gr_max = wdf["GR"].quantile([0.05, 0.95]).values
    wdf["VSH"] = calc_vsh(wdf["GR"], gr_min, gr_max)
    deriv_feats.append("VSH")
    all_feats = base_logs + deriv_feats
    # 拼接标签+掩码
    mask_cols = [f"mask_{t}" for t in reg_targets] + ["mask_LITHO"]
    label_cols = [cls_target] + reg_targets
    full_df = wdf[all_feats + label_cols + mask_cols].copy()
    all_well_data.append((wname, full_df))

# ====================== 7. 按井划分训练/验证/测试集（无数据泄露） ======================
import random
well_names = [w[0] for w in all_well_data]
random.seed(42)
random.shuffle(well_names)
n_total = len(well_names)
n_train = int(n_total * 0.7)
n_val = int(n_total * 0.15)
train_wells = well_names[:n_train]
val_wells = well_names[n_train:n_train+n_val]
test_wells = well_names[n_train+n_val:]
print(f"训练井:{train_wells}\n验证井:{val_wells}\n测试井:{test_wells}")

# 分离三组数据
train_raw = [d for w, d in all_well_data if w in train_wells]
val_raw = [d for w, d in all_well_data if w in val_wells]
test_raw = [d for w, d in all_well_data if w in test_wells]

# ====================== 8. 仅用训练集拟合标准化器 ======================
scaler = StandardScaler()
train_feat_all = []
for df in train_raw:
    feat_mat = df[base_logs + deriv_feats].values
    train_feat_all.append(feat_mat)
train_feat_all = np.vstack(train_feat_all)
scaler.fit(train_feat_all)

# 标准化函数
def scale_df(df):
    feat = df[base_logs + deriv_feats].values
    feat_scaled = scaler.transform(feat)
    df_scaled = df.copy()
    df_scaled[base_logs + deriv_feats] = feat_scaled
    return df_scaled

# ====================== 9. 滑窗生成时序样本并保存npz ======================
def build_dataset(raw_df_list):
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

# 生成三组数据集
X_train, y_l_train, y_r_train, mask_train = build_dataset(train_raw)
X_val, y_l_val, y_r_val, mask_val = build_dataset(val_raw)
X_test, y_l_test, y_r_test, mask_test = build_dataset(test_raw)

# 保存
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