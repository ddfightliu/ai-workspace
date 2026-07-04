import os
import platform
import requests
import subprocess

# 远程hosts地址
HOSTS_URL = "https://raw.hellogithub.com/hosts"
def is_wsl() -> bool:
    """判断当前环境是否为WSL"""
    if platform.system() != "Linux":
        return False
    try:
        with open("/proc/version", "r", encoding="utf-8") as f:
            content = f.read().lower()
            return "microsoft" in content or "wsl" in content
    except Exception:
        return False
def get_hosts_path():
    """获取系统hosts文件路径"""
    sys = platform.system()    
    wsl_flag = is_wsl()

    if sys == "Windows":
        return r"C:\Windows\System32\drivers\etc\hosts"
    elif wsl_flag:
        return "/mnt/c/Windows/System32/drivers/etc/hosts"
    elif sys in ("Darwin", "Linux"):
        return "/etc/hosts"
    else:
        raise OSError("不支持的操作系统")

def fetch_new_hosts():
    """下载最新github hosts内容"""
    headers = {
        "User-Agent": "Mozilla/5.0 Python script"
    }
    resp = requests.get(HOSTS_URL, headers=headers, timeout=15)
    resp.raise_for_status()
    return resp.text

def clean_old_github_hosts(content):
    """清除原有文件里旧的github相关hosts"""
    lines = content.splitlines()
    new_lines = []
    skip = False
    for line in lines:
        # 标记hellogithub区块，全部删除
        if "# ====== GitHub Hosts Start (hellogithub) ======" in line:
            skip = True
        if "# ====== GitHub Hosts End (hellogithub) ======" in line:
            skip = False
            continue
        if not skip:
            new_lines.append(line)
    return "\n".join(new_lines)

def write_hosts(file_path, new_hosts_text):
    """写入hosts，拼接新github规则"""
    # 读取原有hosts
    with open(file_path, "r", encoding="utf-8") as f:
        old_content = f.read()
    # 清理旧github条目
    clean_content = clean_old_github_hosts(old_content)
    # 拼接新内容
    final = (
        clean_content.strip()
        + "\n\n# ====== GitHub Hosts Start (hellogithub) ======\n"
        + new_hosts_text.strip()
        + "\n# ====== GitHub Hosts End (hellogithub) ======\n"
    )
    # 覆盖写入
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(final)

def flush_dns():
    """刷新系统DNS缓存"""
    sys = platform.system()
    if sys == "Windows":
        subprocess.run(["ipconfig", "/flushdns"], check=True)
    elif sys == "Darwin":
        subprocess.run(["sudo", "dscacheutil", "-flushcache"], check=True)
        subprocess.run(["sudo", "killall", "-HUP", "mDNSResponder"], check=True)
    elif sys == "Linux":
        subprocess.run(["sudo", "systemd-resolve", "--flush-caches"], check=True)

def main():
    try:
        hosts_path = get_hosts_path()
        print(f"系统hosts路径：{hosts_path}")
        print("正在拉取最新GitHub hosts...")
        hosts_data = fetch_new_hosts()
        print("拉取成功，正在写入hosts文件...")
        write_hosts(hosts_path, hosts_data)
        print("写入完成，刷新DNS缓存...")
        flush_dns()
        print("✅ 更新完成！无痕窗口打开github.com测试")
    except requests.exceptions.RequestException as e:
        print(f"网络拉取失败：{e}")
    except PermissionError:
        print("❌ 权限不足！")
        print("Windows：右键以管理员运行cmd再执行脚本")
        print("macOS/Linux：使用 sudo python3 update_github_hosts.py")
    except Exception as e:
        print(f"执行出错：{e}")

if __name__ == "__main__":
    main()