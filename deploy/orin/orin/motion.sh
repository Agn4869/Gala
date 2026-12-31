#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
image=horizonrobotics/holomotion:v1.4.0-orin-jp5.1-arm64
case "${1:-list}" in
 list) echo 'taichi  太极抱球 22.2s | shanshenbu  闪身步 14.9s（右踝越限，暂缓上机）'
 echo './motion.sh verify | ./motion.sh check | ./motion.sh start taichi'
 exit 0;;
 verify|check|start) ;;
 *) exit 2;;
esac
sha256sum -c SHA256SUMS
if [[ "$1" == verify ]]; then
 for clip in taichi shanshenbu; do
  sudo docker run --rm --network none -e CLIP="$clip" -v "$PWD:/data:ro" --entrypoint bash "$image" /data/entry.sh verify
 done
 exit 0
fi
if [[ "$1" == start ]]; then
 case "${2:-}" in
 taichi) clip=taichi;;
 shanshenbu) echo '闪身步仅供校验，右踝越限和右髋余量尚未解决。'; exit 3;;
 *) exit 2;;
 esac
fi
sudo docker run --rm --runtime nvidia --gpus all --network host --entrypoint bash "$image" -lc 'holomotion check'
[[ "$1" == start ]] || exit 0
[[ -t 0 ]] || exit 1
sudo docker run --rm --network none -e CLIP="$clip" -v "$PWD:/data:ro" --entrypoint bash "$image" /data/entry.sh verify
echo '即将启动太极低层控制。先确认吊架、专人急停、现场清空、原生控制已释放、无其他控制发布者。采集须单独开启。'
read -r -p '现场确认后输入 START taichi，其他输入取消：' answer
[[ "$answer" == "START taichi" ]] || exit 1
exec sudo docker run --rm -it --runtime nvidia --gpus all --privileged --network host --name holomotion_g1 -e CLIP="$clip" -v "$PWD:/data:ro" --entrypoint bash "$image" /data/entry.sh start
