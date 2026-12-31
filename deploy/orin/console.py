"""Windows operator console. Never starts a motion controller."""
from pathlib import Path
import ipaddress
import os
import subprocess as sp
import sys
from package import verify

ROOT = Path(__file__).resolve().parent
REC = ROOT / 'record'
IP = str(ipaddress.IPv4Address(os.getenv('G1_IP', '192.168.123.164')))
HOST = 'unitree@' + IP
WSL = ['wsl.exe', '-d', os.getenv('G1_WSL', 'Ubuntu-24.04'), '--exec']
def sdk():
    home = sp.check_output(WSL + ['printenv', 'HOME'], cwd=REC, text=True).strip()
    return WSL + [home+'/unitree-g1-venv/bin/python','-u']
def ssh(command):
    sp.run(['ssh', '-t', '-o', 'ConnectTimeout=6', HOST, command], check=True)

def capture(nic):
    print('采集中，确认 lowstate 持续增长。仅在本窗口按 Ctrl+C 结束。', flush=True)
    print(REC / 'results', flush=True)
    proc = sp.Popen(sdk() + ['g1_lowstate_record.py', nic,
        '--disable-robot-state-client', '--disable-motion-switcher-client'], cwd=REC)
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.wait()
    print('采集退出码', proc.returncode)

def network(key):
    sp.run(WSL + ['ip', '-br', '-4', 'addr'], cwd=REC, check=True)
    route = sp.check_output(WSL + ['ip', 'route', 'get', IP], cwd=REC, text=True)
    print(route)
    parts = route.split()
    if 'via' in parts or 'dev' not in parts or 'src' not in parts:
        raise ValueError('未找到直连路由，检查有线 IP 和 VPN。')
    nic = parts[parts.index('dev')+1]
    if input('核对有线网卡，输入 '+nic+' 确认，回车取消：').strip() != nic:
        return
    if key == '5':
        sp.run(sdk() + ['diagnose_g1_topics.py', nic, '--seconds', '10'], cwd=REC, check=True)
    else:
        sp.Popen([sys.executable, '-X', 'utf8', str(Path(__file__).resolve()),
                  '--capture', nic], cwd=REC, creationflags=sp.CREATE_NEW_CONSOLE)
        print('请检查新窗口中的计数。主窗口仍可使用。')

def menu():
    while True:
        print(f"""
G1  |  {HOST}  |  现场工具 v1.0
  1  校验本机部署包       2  查看 Orin 和 Docker 状态
  3  校验远端双轨迹       4  镜像无动作预检
  5  WSL 通信诊断         6  独立窗口采集
  7  打开本次工具数据目录  8  绘制最近一次记录
  S  登录 Orin 部署目录   H  操作手册       0  退出
不自动启动电机。旧版仿真菜单及历史数据不受影响。""")
        try:
            k = input('选择：').strip().lower()
            if k == '0':
                return
            if k == '1':
                verify()
            elif k == '2':
                ssh('hostname && uname -m && sudo docker ps -a && sudo docker images')
            elif k in ('3','4'):
                ssh(REMOTE + ('bash motion.sh verify' if k == '3' else 'bash motion.sh check'))
            elif k in ('5','6'):
                network(k)
            elif k == '7':
                (REC/'results').mkdir(exist_ok=True)
                os.startfile(str(REC/'results'))
            elif k == '8':
                sp.run([sys.executable, 'visualize_g1_lowstate.py'], cwd=REC, check=True)
            elif k == 's':
                ssh(REMOTE + 'pwd && bash motion.sh list && exec bash -i')
            elif k == 'h':
                sp.run(['notepad.exe', str(ROOT/'README.md')], check=True)
        except (KeyboardInterrupt, EOFError):
            return
        except (OSError, ValueError, sp.SubprocessError) as e:
            print('操作未完成，请查阅 README。', e)

if __name__ == '__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--capture':
        try:
            capture(sys.argv[2])
        finally:
            input('按回车关闭采集窗口')
    else:
        menu()
