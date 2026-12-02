# Roadmap

## v0.1 Walk to table

1. Pin HoloMotion version and reproduce upstream simulation.
2. Verify the five-keypoint command interface and build a single-G1 simulation with a fixed table and known pose.
3. Adapt HoloBoxing's motion-prior and supervised Planner pipeline using standing, walking, turning and stopping motions.
4. Establish PPO + AMP as a reference baseline. Keep the hand-written gait only as a diagnostic baseline.
5. Adapt SuperMimic-style differentiable world-model optimization + AMP for the upper Planner, with frozen Decoder and HoloMotion.
6. Compare real simulation performance and training costs. Initial proposed thresholds: 0.15 m position error, 10 degrees heading error, 2 seconds stationary hold, no collisions or falls; tune after baseline testing.

See [training strategy](training_strategy.md) for reuse boundaries, model design and validation.

Later: wrist reach, hand grasp, coordinated transport, perception and task management.
