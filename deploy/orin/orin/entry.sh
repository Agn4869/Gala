#!/usr/bin/env bash
set -euo pipefail

case "$CLIP" in taichi|shanshenbu) ;; *) exit 2;; esac
ROOT="/opt/holomotion"
DEPLOY_DIR="${ROOT}/deployment/unitree_g1_ros2_29dof"
SOURCE_CONFIG="${DEPLOY_DIR}/src/config/g1_29dof_holomotion.yaml"
RUNTIME_CONFIG="/tmp/holomotion_taichi_onnx_robot_config.yaml"
MOTION_DIR="$(mktemp -d /tmp/taichi-onnx.XXXXXX)"
MOTION_FILE="${MOTION_DIR}/${CLIP}.npz"

ln -s /data/${CLIP}.npz "${MOTION_FILE}"

/root/miniconda3/envs/holomotion_deploy/bin/python - "${SOURCE_CONFIG}" "${RUNTIME_CONFIG}" "${MOTION_DIR}" <<'PY'
import sys
from pathlib import Path

import yaml

source, destination, motion_dir = map(Path, sys.argv[1:])
config = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
config["motion_clip_dir"] = str(motion_dir)
config["motion_tracking_model_folder"] = "HoloMotion_motion_tracking_model_v1.4.0"
Path(destination).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
PY

if [[ "$1" == verify ]]; then
  /root/miniconda3/envs/holomotion_deploy/bin/python - "$MOTION_FILE" "$RUNTIME_CONFIG" <<'PY'
import sys,numpy as np,yaml
from pathlib import Path
clip=Path(sys.argv[1])
assert list(Path(yaml.safe_load(Path(sys.argv[2]).read_text())['motion_clip_dir']).glob('*.npz'))==[clip]
with np.load(clip,allow_pickle=False) as f:
    q=f['ref_dof_pos']
    assert q.shape==({'taichi':1110,'shanshenbu':745}[clip.stem],29)
    for key in f.files:
        if key.startswith('ref_'): assert np.isfinite(f[key]).all()
    print(clip.name,q.shape,'OK')
PY
  exit 0
fi
[[ "$1" == start ]] || exit 2
cd "${DEPLOY_DIR}"
exec bash launch_holomotion_29dof_docker.sh \
  --set "robot.config_file=${RUNTIME_CONFIG}" \
  --set "policy.reference_source=zmq,policy.enable_teleop_reference=false" \
  --set "policy.inference_backend=onnx" \
  --set "recording.enabled=false"
