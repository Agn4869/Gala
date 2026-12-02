# HoloBoxing reference

Upstream: https://github.com/HorizonRobotics/HoloMotion/tree/ecbbf2d3cc1ceac9776416778658489907a73565/holoboxing

Inspected upstream commit: `ecbbf2d3cc1ceac9776416778658489907a73565`.

## Reuse boundary

- `training/envs/control.py`: reuse FrozenHoloMotionV2Controller and its five-link masking, FK, observation packing, recurrent cache and action scaling.
- `training/envs/onnx_lower.py`: reuse OnnxLower; requires CUDA.
- `training/envs/mujoco_physics.py`: reference for simulation PD and contact handling. CompetitionPhysics is two-agent specific.
- `training/envs/mujoco_env.py`: reference for reset, measurement and four physics substeps per 20 ms control step. CommonLower expects two agents; do not reuse it unchanged for Gala.
- The competition planner, opponent observations, rewards, AMP and boxing motion decoder are not required for the first Gala milestone.

## Contracts

Five targets: pelvis, left_wrist_yaw_link, right_wrist_yaw_link, left_ankle_roll_link, right_ankle_roll_link. The competition upper output is [B,225], representing [B,5,5,9] (20–100 ms, link, position + rotation X and Z columns in current pelvis coordinates).

The lower wrapper accepts world-frame positions [B,5,5,3], WXYZ quaternions [B,5,5,4], root anchor [B,3], ground-relative root height [B,1], measured root quaternion [B,4], body-frame angular velocity [B,3], and joint positions/velocities [B,29]. It returns absolute joint position targets. Raw ONNX inputs are obs [B,1378], past_key_values [1,2,B,32,4,64], and step_idx [B].

Use the supplied lower config and exported/model_10500.onnx from the matching asset bundle. Upstream training environment specifies Python 3.11, CUDA 12.8-compatible drivers and versioned requirements. Follow upstream setup with a separate uv environment; do not install unverified versions into the Gala base environment.

## Integration status

Gala's initial adapter constructs the upstream lower controller lazily. No GPU inference, gait generation, single-G1 table simulation or hardware operation has been validated. In particular the inspected boxing wrapper fixes five-point masking; pelvis-only gait commands require a different verified interface. The navigation layer returns abstract velocity and heading-rate commands, not ONNX inputs.
