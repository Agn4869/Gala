# Gala v0.1: training and deployment gates

For the existing HoloMotion v1.4.0 field bundle, see [G1 Orin deployment](../deploy/). The gates on this page apply to the Gala V2 planner.

For the single-G1 frozen V2 replay, see the [MuJoCo playback guide](../experiments/v2_replay/README.md). The [planner training notes](v2_planner_training.md) describe published weights, VR references and a goal-conditioned walking experiment.

Gala follows HoloBoxing's learned upper architecture. Use the pinned HoloBoxing code and matching lower assets; keep upstream repositories independent. Python 3.11, uv, and the upstream CUDA requirements are needed on the RTX 4090 server. Install Gala and make the pinned HoloMotion repository importable in the same training environment. Follow [upstream training setup](https://github.com/HorizonRobotics/HoloMotion/blob/ecbbf2d3cc1ceac9776416778658489907a73565/holoboxing/README.zh-CN.md). No new hardware driver is included.

## 1. Assets and data

Copy configs/walk_reach.example.json and fill absolute paths, 29 ONNX-ordered body joint names, matching direct torque motor names and verified effort limits, table geometry names, goal pose and wrist target. The example values and empty lists are placeholders, not a runnable scene. Supply a single-G1 MJCF with a free pelvis, floor, fixed table, five named bodies and direct torque actuators; a compatible FK robot XML is also required. Verify actual model geometry and mass before training. Keep this environment simulation only.

Select licensed public motions, retarget to the correct G1 model and resample to 50 Hz. Clips must be in the scene qpos order, with a scalar fps=50. Include coherent approach, stopping, turning and reaching demonstrations and assign correct task goals in each scene config. Prepare a JSON manifest with entries like {"clip":"clips/walk01.npz","config":"configs/walk01.json","split":"train"}; use disjoint source clips for train and val. No data or weights are bundled.

    python -m gala.learning.prepare --manifest data/manifest.json --output data/prepared

The preparation CLI computes reference C225 windows, runs teacher references through the actual frozen lower, collects measured observations and computes AMP transition pairs. It does not retarget raw human motion itself; verify demonstration quality and exclude unsuitable clips with a documented split. A teacher rollout is not a guarantee of task success.

## 2. Train

    python -m gala.learning.train prior --train data/prepared/prior_train.npz --val data/prepared/prior_val.npz --output runs/prior.pt
    python -m gala.learning.train sl --train data/prepared/sl_train.npz --val data/prepared/sl_val.npz --prior runs/prior.pt --output runs/planner.pt
    python -m gala.learning.ppo_amp --config configs/walk_reach.json --checkpoint runs/planner.pt --expert data/prepared/amp_train.npz --output runs/rl.pt

The initial PPO+AMP trainer is single-environment CPU MuJoCo + CUDA lower inference, not the upstream parallel Warp runner. It is a correctness baseline with logistic AMP reward, not an exact reproduction of all HoloBoxing exploration, discriminator or PPO settings. Expect to tune reward/rollout settings and port the environment to parallel physics for efficient training. The decoder and lower are frozen during PPO. RL checkpoints currently export the policy only, not resumable optimizer state.

## 3. Export and evaluate

    python -m gala.learning.export --checkpoint runs/rl.pt --output runs/upper.onnx
    python experiments/exp01_walk_to_table.py --config configs/walk_reach.json --onnx runs/upper.onnx --episodes 3 --output runs/evaluation.json

Export checks CPU ONNX parity. Evaluation returns a nonzero exit if any trial fails. Repeated fixed-scene episodes are a deterministic smoke check, not a robustness assessment. Before deployment, evaluate independent starts/table poses, log contacts, wrist errors, falls, timeouts and execution latency.

## Contracts

Prior NPZ: reference [N,225]. SL NPZ: reference [N,225], obs [N,75]. AMP NPZ: amp [N,128] (two adjacent 64-D frames). Reference contains five future 20 ms frames, pelvis/left wrist/right wrist/left ankle/right ankle, xyz and X/Z rotation columns in CURRENT pelvis coordinates.

Observation order: q-default (29), qd (29), pelvis angular velocity body frame (3), gravity unit vector body frame (3), goal xy in pelvis frame (2), sin/cos heading error (2), right-wrist goal in pelvis frame (3), phase 0 approach/1 reach (1), pelvis linear velocity body frame (3). Style uses first 64 features (joint offset/velocity, angular velocity, gravity). Same conventions during preparation, SL, RL and evaluation.

## 4. Hardware gate (not implemented)

Only after real closed-loop simulation passes independent trials: verify Unitree SDK and firmware, hand payload/geometry, joint order/limits, timing, emergency stop, fall protection, watchdog and communication timeout. Test with qualified on-site supervision. Do not connect the unverified simulation adapter to hardware.

## Status

Code for data contracts/preparation, motion prior and SL training, single-G1 simulation bridge, PPO+AMP reference training, upper ONNX export and evaluation has been added. Actual public retargeted data, scene XML, lower assets, trained weights and GPU/physics acceptance results are still required. The code has not been executed against the real upstream GPU environment; no successful training, robot walk or deployment is claimed.
