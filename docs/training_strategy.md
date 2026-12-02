# Gala learning-first training strategy

## Decision

The main route follows HoloBoxing's learned Planner + spherical motion latent + frozen Motion Decoder + frozen HoloMotion V2 controller. The hand-written five-point gait remains a diagnostic baseline, not the main motion generator. Preserve the upstream repositories.

For the first task (walk to a known table pose, stand and reach with the right wrist), learn a motion prior from standing, walking, turning, stopping, reaching and transition references. Initialize the task Planner using supervised demonstrations with causal measured states and task goals. PPO + AMP is the main v0.1 training route. The following SuperMimic-style model-based optimization + AMP proposal is optional research after v0.1, not a deployment prerequisite or existing drop-in integration.

## Reuse map

- HoloBoxing prepare_prior.py, motion_prior.py, train_prior.py: reference preparation and motion representation; adapt data to Gala tasks.
- train_sl.py, spherical_actor.py: adapt goal conditioning and normalization; keep latent/decoder contract.
- train_rl.py and rsl_rl: reference PPO baseline, AMP feature extraction, discriminator and replay logic; adapt task observations/rewards and single-G1 environment.
- envs/control.py and onnx_lower.py: frozen physical execution controller.
- SuperMimic (https://github.com/HybridRobotics/supermimic): reference for replay, learned dynamics, imagined rollout, BPTT and critic bootstrap. Its original action/state/reward definitions target a motion tracker, not Gala's latent Planner; adapt rather than substitute unchanged.

## Differentiable closed-loop model

Real simulator path: measured state + table goal -> Planner -> 32-D normalized latent -> frozen Decoder -> 225-D reference -> frozen HoloMotion ONNX + PD -> MuJoCo -> next measured state.

Learn a differentiable surrogate for this combined execution stack at the 20 ms Planner time step. Prefer an initial model conditioned on the decoded reference and state, or a direct latent-action model as an ablation. Include sufficient robot state, recent commands/state history or a learned recurrent representation to account for the lower controller's cache. A single pose is not necessarily Markov. Predict next robot state and any required AMP features, contact/fall/termination signals and task geometry consistently. Table pose can remain an exogenous constant for the first task. Extend state to object motion/contact for later manipulation.

During data collection, use the actual frozen HoloMotion and physics, not the surrogate. Fit the surrogate on real simulation transitions and validate short multi-step predictions on held-out trajectories. During policy optimization, freeze surrogate, decoder and discriminator parameters while retaining gradients through their differentiable computations; never backpropagate through the deployed ONNX runtime. Train the critic and discriminator in separate updates. Train AMP on actual simulated transitions and reference motion features using compatible conventions; check imagined style rewards against real rollout rewards. Use short horizons and periodic real rollouts to reduce model exploitation.

Suggested objective: maximize discounted task reward + weighted AMP reward - safety/action regularizers, optionally with critic bootstrap. Validate goal success, position/yaw errors, stationary hold, collision/fall rates, style, training time and GPU-hours at matched budgets. Do not assume SuperMimic's published speedup transfers to this task.

## Milestones

1. Pin and reproduce HoloBoxing lower; build one-G1/table scene and measured-state observation contract.
2. Prepare and split navigation motions; fit and validate decoder.
3. Initialize Planner by supervised learning; validate real rollouts.
4. Train PPO + AMP reference and collect replay.
5. Fit closed-loop world model, verify multi-step prediction and gradient flow.
6. Train SuperMimic-style + AMP Planner and compare against PPO + AMP and task-only ablation.
7. Only after validated simulation, consider separate hardware deployment safety work.

Status: Gala contains an initial prior/SL/PPO+AMP pipeline and simulation interface (see deployment.md); no real GPU/physics validation or trained policy is available yet. The world-model variant remains design only.
