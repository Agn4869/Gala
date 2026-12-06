"""Learner configuration. The Phyzoic preset is applied before user overrides."""

import argparse
import os
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[3])


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim_backend", choices=("mjlab", "phyzoic"), default="mjlab")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--no_compile", action="store_true", help="eager autograd for native Windows validation"
    )
    parser.add_argument("--robot", type=str, default="g1", help="robot package under instanttrack/ (g1)")
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=320_000)
    parser.add_argument("--buffer_steps", type=int, default=1000)
    parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--goal_frames", type=int, default=10)
    parser.add_argument("--hist", type=int, default=10)
    parser.add_argument("--wm_window", type=int, default=8)
    parser.add_argument("--wm_batches", type=int, default=10)
    parser.add_argument("--wm_batch", type=int, default=2048)
    parser.add_argument(
        "--pi_batch",
        type=int,
        default=4096,
        help="effective actor batch; unchanged when using --pi_microbatch",
    )
    parser.add_argument(
        "--pi_microbatch",
        type=int,
        default=0,
        help="actor imagination chunk size (0=pi_batch); gradients accumulate across chunks and optimizer steps once",
    )
    parser.add_argument(
        "--fk_reuse",
        action="store_true",
        help="reuse reward FK body positions for actor bootstrap and critic features",
    )
    parser.add_argument(
        "--fk_layered",
        action="store_true",
        help="evaluate differentiable FK in batches grouped by kinematic tree depth",
    )
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--action_noise", type=float, default=0.1)
    parser.add_argument("--critic_epochs", type=int, default=5)
    parser.add_argument("--critic_minibatches", type=int, default=4)
    parser.add_argument("--no_critic", action="store_true")
    # ---- InstantTrack options (defaults reproduce SuperMimic) ----
    parser.add_argument("--wm_hidden", type=str, default="2048,2048,2048", help="world-model MLP widths")
    parser.add_argument(
        "--enc_hidden", type=str, default="2048,1024,512,256", help="motion-encoder MLP widths"
    )
    parser.add_argument(
        "--dec_hidden", type=str, default="2048,1024,512,256", help="shared-decoder MLP widths"
    )
    parser.add_argument(
        "--no_sync", action="store_true", help="remove host-device synchronizations from the update loop"
    )
    parser.add_argument("--demo_replay", action="store_true",
                        help="DiffMimic demonstration replay: imagined states that fail are replaced by the reference state")  # fmt: skip
    parser.add_argument("--demo_replay_thr", type=float, default=0.0,
                        help="also replay when the mean squared tracked-body position error exceeds this (m^2; DiffMimic's pose threshold)")  # fmt: skip
    parser.add_argument(
        "--fail_reset",
        type=float,
        default=0.0,
        help="share of resets sampled one bin before recent termination points (anti-forgetting of hard clips)",
    )
    parser.add_argument(
        "--imag_action_noise",
        type=float,
        default=0.0,
        help="reparameterized Gaussian action noise in imagination",
    )
    parser.add_argument(
        "--fused_adam", action="store_true", help="fused Adam kernels and a compiled critic update"
    )
    parser.add_argument("--wm_foot_weight", type=float, default=0.0,
                        help="contact-aware world-model loss: weight of foot position/velocity errors at frames where the foot is on the ground")  # fmt: skip
    parser.add_argument("--anchored", action="store_true",
                        help="imagination anchored to logged trajectories: s_{t+1} = s^real_{t+1} + f(s_t, pi) - f(s^real_t, a^data)")  # fmt: skip
    parser.add_argument(
        "--pi_beta1", type=float, default=0.9, help="Adam beta1 of the policy (SHAC uses 0.7)"
    )
    parser.add_argument(
        "--pi_clip_value",
        type=float,
        default=0.1,
        help="element-wise policy gradient clip after the norm clip (<= 0: off)",
    )
    parser.add_argument(
        "--torch_profile",
        type=int,
        default=0,
        help="profile this many iterations after warm-up with torch.profiler, report, exit",
    )
    parser.add_argument(
        "--fused_rot",
        action="store_true",
        help="elementwise 3x3 products (fused by torch.compile) instead of cuBLAS bmm",
    )
    parser.add_argument("--compile_more", action="store_true",
                        help="also compile the per-sim-step MDP heads (reward, termination, obs, goal), the WM normalizer inputs, and the critic bootstrap")  # fmt: skip
    parser.add_argument(
        "--cudagraphs",
        action="store_true",
        help="torch.compile mode='reduce-overhead' (CUDA graphs) for the update loop",
    )
    parser.add_argument(
        "--muon",
        action=argparse.BooleanOptionalAction,
        help="Muon for the hidden weight matrices of the world model and policy (same lr schedule, match_rms_adamw scaling), Adam for the rest",
    )
    parser.add_argument(
        "--muon_on", type=str, default="pi,wm", help="which networks use Muon with --muon: any of pi, wm"
    )
    parser.add_argument(
        "--wm_specnorm",
        action="store_true",
        help="spectral normalization of the world model's hidden layers (smoother model, lower BPTT gradient variance; Zhang et al., NeurIPS 2023)",
    )
    parser.add_argument(
        "--cuda_graph",
        action="store_true",
        help="capture one world-model update and one policy + critic update (forward, backward, optimizer) as CUDA graphs and replay them (needs --no_sync --fused_adam)",
    )
    parser.add_argument("--pi_ema", type=float, default=0.0,
                        help="Polyak average of the policy weights (decay per update); checkpoints store the average as 'pi'")  # fmt: skip
    parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
    parser.add_argument("--wm_contact", type=float, default=0.0,
                        help="contact-mode world model (per-mode increment heads mixed by predicted foot contact); weight of the contact BCE loss")  # fmt: skip
    parser.add_argument(
        "--contact_reward",
        type=float,
        default=0.0,
        help="weight of the contact-matching / anti-slip reward term in imagination (evaluation reward unchanged)",
    )
    parser.add_argument(
        "--root_reward",
        type=float,
        default=0.0,
        help="weight of a wide-kernel global root position term in imagination (evaluation reward unchanged)",
    )
    parser.add_argument(
        "--ref_residual",
        type=float,
        default=0.0,
        help="policy outputs a correction on top of beta x the next reference joint pose (0 = paper: offset from the default pose)",
    )
    parser.add_argument(
        "--pi_experts",
        type=int,
        default=1,
        help="policy decoders mixed by a gate on the motion latent (1 = paper)",
    )
    parser.add_argument(
        "--pi_simba",
        type=str,
        default="",
        help="policy encoder/decoder as SimBa residual stacks, '<width>x<blocks>' (e.g. 512x2)",
    )
    parser.add_argument(
        "--batch_goal_enc",
        action="store_true",
        help="encode the H goals of each imagined rollout in one batch before the rollout (same result, fewer, larger kernels)",
    )
    parser.add_argument(
        "--wm_ens", type=int, default=1, help="world-model heads on a shared trunk (1 = paper)"
    )
    parser.add_argument(
        "--wm_ens_pen",
        type=float,
        default=0.0,
        help="imagination reward penalty on the heads' disagreement (normalized increment variance)",
    )
    parser.add_argument(
        "--root_reward_std", type=float, default=1.0, help="kernel width (m) of --root_reward"
    )
    parser.add_argument(
        "--wm_only_iters", type=int, default=500, help="world-model-only iterations at the start"
    )
    parser.add_argument(
        "--course_foothold_weight",
        type=float,
        default=0.0,
        help="weight of absolute foothold tracking on a Phyzoic course",
    )
    parser.add_argument("--lr_decay_iters", type=int, default=250_000)
    parser.add_argument("--ckpt_every", type=int, default=2000)
    parser.add_argument(
        "--ckpt_minutes",
        type=float,
        default=3.0,
        help="also checkpoint every n minutes of training wall-clock",
    )
    parser.add_argument(
        "--max_hours", type=float, default=None, help="stop after this much training wall-clock"
    )
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument(
        "--tensorboard", action="store_true", help="write scalar summaries under <log_dir>/tensorboard"
    )
    parser.add_argument(
        "--memory_diagnostics", action="store_true", help="record CUDA memory by phase and phase timings"
    )
    parser.add_argument(
        "--motion_dir", type=str, default=None, help="defaults to the robot's motion directory"
    )
    parser.add_argument("--log_dir", type=str, default=os.path.join(REPO, "logs", "run"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--amp", type=str, default="bf16", choices=["none", "bf16"], help="autocast dtype for MLP matmuls"
    )
    parser.add_argument("--box_task", choices=("lift", "place"))
    parser.add_argument(
        "--initialize_from",
        help="Warm-start actor and dynamics for a new task; start a new replay and optimizer.",
    )
    parser.add_argument(
        "--policy_profile", choices=("instanttrack", "holomotion-v1.4.0"), default="instanttrack"
    )
    actor_group = parser.add_mutually_exclusive_group()
    actor_group.add_argument(
        "--holomotion_joint", action="store_true", help="Use ten-frame joint attention without KV cache"
    )
    actor_group.add_argument(
        "--holomotion_temporal",
        action="store_true",
        help="Use 32-step causal attention in the HoloMotion actor",
    )
    parser.add_argument(
        "--family_balanced_resets",
        action="store_true",
        help="Balance reset sampling across motion families and clips",
    )
    args = parser.parse_args(argv)
    if args.pi_microbatch < 0:
        parser.error("--pi_microbatch must be >= 0")
    if args.cuda_graph and 0 < args.pi_microbatch < args.pi_batch:
        parser.error("--pi_microbatch is not compatible with --cuda_graph")
    holomotion_profile = args.policy_profile == "holomotion-v1.4.0"
    if args.holomotion_joint and not holomotion_profile:
        parser.error("--holomotion_joint requires --policy_profile holomotion-v1.4.0")
    if args.cuda_graph and args.holomotion_joint and args.muon:
        parser.error("Joint Attention CUDA Graph requires --no-muon for capturable fused Adam")
    if holomotion_profile:
        if (
            args.sim_backend != "phyzoic"
            or args.robot != "g1"
            or args.box_task
            or os.environ.get("PHYZOIC_IT_TERRAIN")
            or args.initialize_from
            or args.anchored
            or args.demo_replay
            or (args.cuda_graph and not args.holomotion_joint)
            or args.cudagraphs
        ):
            parser.error(
                "The HoloMotion profile currently supports regular Phyzoic G1 tracking and same-profile resume."
            )
        # The HoloMotion observation includes the reference and robot state together.
        # Goal-only pre-encoding belongs to the original InstantTrack path.
        args.hist, args.batch_goal_enc = 1, False
    if args.holomotion_temporal:
        if not holomotion_profile:
            parser.error("--holomotion_temporal requires --policy_profile holomotion-v1.4.0")
        from phyzoic_instanttrack.holomotion_temporal import CONTEXT

        args.hist = CONTEXT
        if args.buffer_steps < CONTEXT:
            parser.error("Replay capacity must cover the HoloMotion context window.")

    if args.holomotion_joint:
        from phyzoic_instanttrack.holomotion_joint import HISTORY

        args.hist = HISTORY
        if min(args.warmup_steps, args.buffer_steps) < max(HISTORY, args.wm_window):
            parser.error("Warmup and replay capacity must cover the actor history and world-model window.")

    return args


def phyzoic_flags(args, n: int, run_dir: Path, saved: dict | None = None) -> list[str]:
    """Resolve host preset and saved network shapes. Explicit CLI overrides are appended by the caller."""
    # v1.2 algorithm preset; Windows compilation/graph use is explicit.
    flags = [
        "--sim_backend",
        "phyzoic",
        "--device",
        args.device,
        "--num_envs",
        str(n),
        "--motion_dir",
        str(args.motion_dir),
        "--log_dir",
        str(run_dir),
        "--pi_ema",
        ".995",
        "--no_sync",
        "--fused_rot",
        "--fused_adam",
        "--lr",
        "4e-4",
        "--wm_batches",
        "5",
        "--wm_hidden",
        "1024,1024,1024",
        "--fail_reset",
        ".3",
        "--contact_reward",
        ".25",
        "--ref_residual",
        "1",
        "--muon",
        "--batch_goal_enc",
        "--enc_hidden",
        "1024,512,256",
        "--dec_hidden",
        "1024,512,256",
    ]
    if saved is not None:
        if "policy_profile" in saved:
            flags += ["--policy_profile", saved["policy_profile"]]
        if saved.get("holomotion_joint"):
            flags += ["--holomotion_joint"]
        if not saved.get("muon", True):
            flags += ["--no-muon"]
        if saved.get("holomotion_temporal"):
            flags += ["--holomotion_temporal"]
        # Preserve model shapes on resume; explicit learner arguments
        # remain last and can override compatible training settings.
        for name in (
            "wm_hidden",
            "enc_hidden",
            "dec_hidden",
            "goal_frames",
            "hist",
            "horizon",
            "wm_contact",
            "wm_ens",
            "pi_experts",
            "pi_simba",
            "ref_residual",
            "muon_on",
            "pi_ema",
        ):
            if name in saved:
                flags += [f"--{name}", str(saved[name])]
        if saved.get("wm_specnorm"):
            flags += ["--wm_specnorm"]
    if args.compile_updates:
        flags += ["--compile_more"]
    else:
        flags += ["--no_compile"]
    if args.cuda_graph:
        flags += ["--cuda_graph"]
    if args.checkpoint:
        flags += ["--resume", str(args.checkpoint)]
    if args.box_task:
        flags += ["--box_task", args.box_task]
    return flags
