# Gala v0.1: training and deployment gates

Only the upper policy is trained. Use the upstream pinned HoloBoxing MotionPrior, geometry and lower controller; keep the repositories separate. Use Python 3.11 and the upstream HoloBoxing requirements/CUDA instructions on the 4090 server. Make both repo roots importable in that environment (PYTHONPATH or editable installation). No new hardware driver is included.

## Dataset contract

Two separate clip-level splits (train/val, NPZ, float32, no pickle).
Prior data: reference [N,225]. SL data: reference [N,225] and obs [N,75] paired by current measured simulation state. Reference has five future 20 ms frames, five points in upstream order, xyz and X/Z rotation columns in CURRENT measured pelvis frame. Do not use future states as policy observations or fit statistics on validation data.

Observation order: q-default (29), qd (29), pelvis angular velocity body frame (3), gravity unit vector body frame (3), goal xy in pelvis frame (2), sin/cos heading error (2), right-wrist goal in pelvis frame (3), phase 0 approach/1 reach (1), pelvis linear velocity body frame (3). Use ONNX joint order. Same conventions during SL, RL and deployment.

Public motion clips must be retargeted to the correct G1 model, split by source and license, and converted to this contract. For SL, use teacher rollouts through the frozen lower policy to collect measured-state/goal observations, not merely ideal pose playback.

## Implemented CLI

In the configured upstream Python environment, from Gala:

    python -m gala.learning.train prior --train data/prior_train.npz --val data/prior_val.npz --output runs/prior.pt
    python -m gala.learning.train sl --train data/sl_train.npz --val data/sl_val.npz --prior runs/prior.pt --output runs/planner.pt
    python -m gala.learning.export --checkpoint runs/planner.pt --output runs/upper.onnx

The export checks CPU ONNX numerical parity. These commands require genuine input data; no pretrained Gala weights are bundled. The learned reference bridge converts the upper ONNX output into world poses for the frozen lower.

## Outstanding before deployment

- Obtain public motions; implement/verify reference-window preprocessing and measured teacher collection.
- Implement and test a single-G1 MuJoCo scene with table, state feedback, goal/phase logic, contact and fall detection.
- Port HoloBoxing PPO + AMP runner to the Gala observation/action/reward contract. Train and validate real physics, including transition from walking to reaching. Decoder and lower remain frozen.
- Check ONNX execution and timing on actual GPU, validate scene contacts, wrist and base targets, stop behavior and failure rates on independent trials.
- Hardware only after separate integration of the correct Unitree SDK, limits, watchdog, emergency stop, fall protection and qualified on-site supervision.

No GPU, training or physical test is implied by the code submission. This is a staged implementation, not a deployable trained robot policy.
