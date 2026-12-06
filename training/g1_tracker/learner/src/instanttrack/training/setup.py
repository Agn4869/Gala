"""Assemble the simulator, replay and learning modules in their seeded initialization order."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Any
import json
import os
import time
import torch
from torch import nn
from .optimizers import build_optimizers
from .execution import compiler
from .checkpoints import restore
from instanttrack.buffer import ReplayBuffer
from instanttrack.mdp import MDP
from instanttrack.motion import MotionLib
from instanttrack.sensing import ObsPipeline


@dataclass
class TrainingSystem:
    robot: Any
    kin: Any
    motion: MotionLib
    layout: Any
    mdp: MDP
    pipe: ObsPipeline
    unpack_state: Callable
    wm: nn.Module
    pi: nn.Module
    critic: nn.Module
    opt_wm: Any
    opt_pi: Any
    opt_v: Any
    pi_avg: nn.Module | None
    env: Any
    replay: ReplayBuffer
    start_iteration: int
    wall_offset: float
    sim_steps: int


def simulation_backend(name: str):
    if name == "phyzoic":
        from phyzoic_instanttrack.env import PHYSICS_DT, TrackingSim, make_sim
    else:
        from instanttrack.env import PHYSICS_DT, TrackingSim, make_sim
    return PHYSICS_DT, TrackingSim, make_sim


def build_system(args, profile_stage, backend) -> TrainingSystem:
    dev = args.device
    holomotion_profile = args.policy_profile == "holomotion-v1.4.0"
    compile_ = compiler(args)
    from instanttrack.dr import XiLayout

    PHYSICS_DT, TrackingSim, make_sim = backend
    from instanttrack.kinematics import Kinematics
    from instanttrack.mdp import inv_dim, unflatten_state
    import instanttrack.networks as networks
    import instanttrack.rotations as rotations
    from instanttrack.networks import Critic, Policy, WorldModel
    from instanttrack.robot import get_robot

    mdp_class, motion_class, model_class, unpack = MDP, MotionLib, WorldModel, unflatten_state
    robot = get_robot(args.robot)
    if holomotion_profile:
        from phyzoic_instanttrack.holomotion_v14 import HoloMotionMDP, make_holomotion_policy, robot_spec

        mdp_class = HoloMotionMDP
        robot = robot_spec(robot)
    if args.sim_backend == "phyzoic" and not args.box_task:
        from phyzoic_instanttrack.platform_tracking import active as platform_feedback_active

        if platform_feedback_active():
            from phyzoic_instanttrack.platform_tracking import PlatformDynamics, PlatformMDP

            model_class, mdp_class = PlatformDynamics, PlatformMDP
    if args.box_task:
        if args.sim_backend != "phyzoic" or args.demo_replay or args.wm_foot_weight or args.wm_contact:
            raise ValueError("Box tracking requires Phyzoic and the standard unanchored G1 world model.")
        from phyzoic_instanttrack.box import BoxMotion, BoxMDP, BoxWorldModel, unpack_box_state

        motion_class, mdp_class, model_class, unpack = BoxMotion, BoxMDP, BoxWorldModel, unpack_box_state
    J = robot.num_joints
    t_references = time.perf_counter()
    kin = Kinematics(robot, dev, exported=args.sim_backend == "phyzoic")
    kin.layered = args.fk_layered
    motion = motion_class.from_dir(args.motion_dir or robot.motion_dir, robot, kin, dev)
    profile_stage("references_loaded", elapsed_s=time.perf_counter() - t_references)
    layout = XiLayout(robot, dev)
    mdp_args = (
        kin,
        motion,
        torch.tensor(robot.default_joint_pos_list(), device=dev),
        layout.dim,
        robot.sensing,
    )
    mdp = mdp_class(*mdp_args, joint_names=robot.joint_names) if holomotion_profile else mdp_class(*mdp_args)
    pipe = ObsPipeline(robot, mdp, layout, dev, PHYSICS_DT)
    assert not args.anchored or (
        args.no_sync and not pipe.stateful
    ), "--anchored needs --no_sync and a stateless sensing model"
    K, Hh = args.goal_frames, args.hist
    GOAL_DIM = motion.goal_dim(K)
    CRITIC_IN = inv_dim(J) + mdp.critic_extra + GOAL_DIM

    widths = lambda s: tuple(int(x) for x in s.split(","))  # noqa: E731
    networks.RunningNorm.no_sync = args.no_sync
    rotations.ELEMENTWISE = args.fused_rot
    t_networks = time.perf_counter()
    wm = model_class(J, layout.dim, use_prev_action=robot.has_action_delay, hidden=widths(args.wm_hidden),
                    contact_modes=args.wm_contact > 0, ens_heads=args.wm_ens).to(dev)  # fmt: skip
    if holomotion_profile:
        pi = make_holomotion_policy(robot.joint_names, vars(args)).to(dev)
    else:
        pi = Policy(mdp.obs_dim, GOAL_DIM, J, hist=Hh, enc_hidden=widths(args.enc_hidden), dec_hidden=widths(args.dec_hidden),
                    ref_residual=args.ref_residual, experts=args.pi_experts, simba_arch=args.pi_simba).to(dev)  # fmt: skip
        if args.ref_residual > 0:
            pi.set_reference_action(mdp.default_q, torch.tensor(robot.action_scale_list(), device=dev))
    critic = Critic(CRITIC_IN).to(dev)
    if args.wm_specnorm:  # hidden Linear layers only (the zero-initialized output layer stays free)
        lins = [m for m in wm.net if isinstance(m, nn.Linear)]
        for m in lins[1:-1]:
            nn.utils.parametrizations.spectral_norm(m)
    opt_wm, opt_pi, pi_avg, opt_v = build_optimizers(args, wm, pi, critic)
    with open(os.path.join(args.log_dir, "model_sizes.json"), "w") as size_file:
        json.dump(
            {
                name: sum(p.numel() for p in module.parameters())
                for name, module in (("actor", pi), ("world_model", wm), ("critic", critic))
            },
            size_file,
            indent=2,
        )
    profile_stage("networks_initialized", elapsed_s=time.perf_counter() - t_networks)
    start_it, wall_offset, sim_steps = restore(args, wm, pi, critic, pi_avg, opt_wm, opt_pi, opt_v)
    FEET = (
        [robot.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
        if robot.name == "g1"
        else []
    )
    FOOT_IDS = torch.tensor(FEET, dtype=torch.long, device=dev)
    mdp.feet = FOOT_IDS  # Avoid host-to-device index copies during eager CUDA capture.
    mdp.course_foothold_weight = args.course_foothold_weight
    if args.sim_backend == "phyzoic" and os.environ.get("PHYZOIC_IT_TERRAIN"):
        from phyzoic_instanttrack.athletic_contacts import configure_sole_tracking

        configure_sole_tracking(mdp)
    assert args.contact_reward == 0 or FEET, "--contact_reward needs foot bodies (g1)"
    t_environment = time.perf_counter()
    sim_cfg = make_sim(robot)
    if args.compile_more:
        # the simulator wrapper calls these once per control step in eager mode otherwise (FK + rotations: thousands of kernels)
        mdp.reward, mdp.termination, mdp.obs = (
            compile_(mdp.reward),
            compile_(mdp.termination),
            compile_(mdp.obs),
        )
        motion.goal = compile_(motion.goal)
    env_kwargs = {"randomize": False} if holomotion_profile else {}
    env = TrackingSim(
        sim_cfg,
        args.num_envs,
        robot,
        motion,
        mdp,
        dev,
        gamma=args.gamma,
        fail_reset=args.fail_reset,
        family_balanced_resets=args.family_balanced_resets,
        **env_kwargs,
    )
    profile_stage("phyzoic_environment_created", elapsed_s=time.perf_counter() - t_environment)
    t_buffer = time.perf_counter()
    buffer = ReplayBuffer(
        args.buffer_steps,
        args.num_envs,
        dev,
        J,
        layout.dim,
        mdp.obs_dim if pipe.stateful else None,
        pipe.state_dim if pipe.stateful else None,
        extra_state_dim=12 if args.box_task else 0,
    )
    profile_stage("replay_buffer_initialized", elapsed_s=time.perf_counter() - t_buffer)
    return TrainingSystem(
        robot,
        kin,
        motion,
        layout,
        mdp,
        pipe,
        unpack,
        wm,
        pi,
        critic,
        opt_wm,
        opt_pi,
        opt_v,
        pi_avg,
        env,
        buffer,
        start_it,
        wall_offset,
        sim_steps,
    )
