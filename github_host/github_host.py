import os
import platform
import requests
from tqdm import tqdm

# GitHub 相关域名列表
GH_DOMAINS = [
    "github.com",
    "www.github.com",
    "api.github.com",
    "gist.github.com",
    "codeload.github.com",
    "github.io",
    "raw.githubusercontent.com",
    "assets-cdn.github.com",
    "github.global.ssl.fastly.net"
]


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
    sys_type = platform.system()
    print("系统类型 sys_type:", sys_type)
    wsl_flag = is_wsl()
    print("是否WSL环境:", wsl_flag)

    if sys_type == "Windows":
        # 原生Windows
        return [r"C:\Windows\System32\drivers\etc\hosts"]
    elif wsl_flag:
        # WSL环境：同时返回Windows主机hosts + WSL内部hosts
        windows_hosts = r"/mnt/c/Windows/System32/drivers/etc/hosts"
        wsl_hosts = "/etc/hosts"
        return [windows_hosts, wsl_hosts]
    else:
        # 纯Linux / MacOS
        return ["/etc/hosts"]

def get_github_ip(domain):
    headers = {"Accept": "application/dns-json"}
    # 主接口：阿里云DNS
    url1 = f"https://dns.alidns.com/resolve?name={domain}&type=A"

    resp = requests.get(url1, headers=headers, timeout=10)
    data = resp.json()
    if "Answer" in data and len(data["Answer"]) > 0:
        return data["Answer"][0]["data"]
    return None

def build_hosts_rules():
    lines = ["# ===== GitHub Auto Hosts Start =====\n"]
    print("\n正在批量查询域名IP...")
    # tqdm 生成进度条
    for domain in tqdm(GH_DOMAINS, desc="解析域名", ncols=80):
        tqdm.write(f"正在查询：{domain}")
        ip = get_github_ip(domain)
        tqdm.write(f"对应host: {ip}")
        if ip:
            lines.append(f"{ip}    {domain}\n")
    lines.append("# ===== GitHub Auto Hosts End =====\n\n")
    return "".join(lines)

def update_hosts():
    hosts_file = get_hosts_path()[0]
    new_rules = build_hosts_rules()
    # 读取并清理旧区块
    with open(hosts_file, "r", encoding="utf-8") as f:
        content = f.read()
    start_mark = "# ===== GitHub Auto Hosts Start =====\n"
    end_mark = "# ===== GitHub Auto Hosts End =====\n\n"
    if start_mark in content and end_mark in content:
        left = content.split(start_mark)[0]
        right = content.split(end_mark)[1]
        clean_content = left + right
    else:
        clean_content = content

    final_content = clean_content + new_rules
    with open(hosts_file, "w", encoding="utf-8") as f:
        f.write(final_content)
    print("\n✅ Hosts 更新完成！")

    # 刷新DNS缓存
    sys_name = platform.system()
    wsl_flag = is_wsl()
    if sys_name == "Windows" or wsl_flag:
        os.system("ipconfig /flushdns")
        print("✅ Windows DNS 缓存已刷新")
    elif sys_name == "Darwin":
        os.system("sudo dscacheutil -flushcache; sudo killall -HUP mDNSResponder")
        print("✅ Mac DNS 缓存已刷新")
    else:
        os.system("sudo systemd-resolve --flush-caches")
        print("✅ Linux DNS 缓存已刷新")

if __name__ == "__main__":
    try:
        update_hosts()
    except PermissionError:
        print("\n❌ 权限不足！")
        print("Windows：右键以管理员身份运行终端再执行脚本")
        print("Mac/Linux：使用 sudo python3 xxx.py 运行")
    except Exception as e:
        print(f"\n❌ 执行失败：{str(e)}")