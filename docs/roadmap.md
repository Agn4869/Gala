# Roadmap

## v0.1 Walk to Table and Reach

1. Reproduce pinned HoloBoxing lower and verify five-point interface.
2. Select public G1-compatible standing, walking, turning, stopping, reaching and transition motions; record licenses and split by source clip.
3. Fit motion prior; measure reconstruction accuracy and real physical tracking.
4. Collect measured-state demonstrations and initialize the goal-conditioned Planner.
5. Train Planner with PPO + AMP in a single-G1/table environment; keep Decoder and HoloMotion frozen.
6. Export Planner + Decoder ONNX, check numerical parity and run closed-loop MuJoCo evaluation. Measure pose, wrist, hold, collision and fall metrics.
7. Hardware deployment is a separate gated milestone: validate robot/hand mass, joint mapping, timing, watchdog, emergency stop and fall protection. No untested hardware commands.

Targets (provisional): goal position ≤ 0.15 m, yaw ≤ 10 degrees, wrist ≤ 0.05 m, hold ≥ 2 s, no collisions/falls.

SONIC is optional reference data; SuperMimic is optional research after the PPO + AMP baseline. Hand-coded gait is diagnostic only.

Later: dexterous grasp/release, carry/place, perception, task manager.
