"""Native numerical acceptance and learned-policy playback."""
import json
import os
import time
import torch
from instanttrack.robot import get_robot
from instanttrack.kinematics import Kinematics
from instanttrack.motion import MotionLib
from instanttrack.mdp import MDP, MAX_STEP_REWARD, flatten_state, unflatten_state
from instanttrack.dr import XiLayout
from instanttrack.networks import Policy
from instanttrack.rotations import quat_to_mat
from .env import TrackingSim, make_sim
from .frames import basis
from .settings import z_up_host


def components(device, motion_dir, box_task=None, *, profile='instanttrack'):
    spec = get_robot('g1')
    motion_type, mdp_type = MotionLib, MDP
    mdp_kwargs = {}
    if profile == 'holomotion-v1.4.0':
        if box_task or os.environ.get('PHYZOIC_IT_TERRAIN'):
            raise ValueError('The HoloMotion profile requires regular G1 tracking.')
        from .holomotion_v14 import HoloMotionMDP, robot_spec
        spec = robot_spec(spec)
        mdp_type = HoloMotionMDP
        mdp_kwargs['joint_names'] = spec.joint_names
    kin = Kinematics(spec, device, exported=True)
    if box_task:
        from .box import BoxMotion, BoxMDP
        motion_type, mdp_type = BoxMotion, BoxMDP
    elif os.environ.get('PHYZOIC_IT_TERRAIN'):
        from .platform_tracking import active, PlatformMDP
        if active():
            mdp_type = PlatformMDP
    motion = motion_type.from_dir(str(motion_dir), spec, kin, device)
    if not motion.names:
        raise ValueError(f'No reference clips in {motion_dir}')
    mdp = mdp_type(kin, motion, torch.tensor(spec.default_joint_pos_list(), device=device),
                   XiLayout(spec, device).dim, spec.sensing, **mdp_kwargs)
    return spec, kin, motion, mdp


@torch.no_grad()
def run(args, n, run_dir, launcher, session=None):
    checkpoint = getattr(args, 'checkpoint', None)
    ck = torch.load(checkpoint, map_location=args.device, weights_only=False) if checkpoint else None
    profile = ck['args'].get('policy_profile', 'instanttrack') if ck else 'instanttrack'
    onnx_path = getattr(args, 'onnx', None)
    if onnx_path and profile != 'holomotion-v1.4.0':
        raise ValueError('ONNX eval requires a HoloMotion-profile checkpoint.')
    if profile == 'holomotion-v1.4.0' and (session is not None or getattr(args, 'phase_policies', None)):
        raise ValueError('The HoloMotion profile requires its own evaluation environment and a single policy.')
    if session is None:
        spec, kin, motion, mdp = components(args.device, args.motion_dir, args.box_task, profile=profile)
        env = TrackingSim(make_sim(spec), n, spec, motion, mdp, args.device,
                          eval_mode=True, randomize=False, reset_noise=False,
                          showcase=args.gui and args.command == 'play' and n == 1 and z_up_host())
    else:
        spec, kin, motion, mdp, env = session
    report = dict(command=args.command, backend='phyzoic', host_build=os.environ.get('PHYZOIC_IT_BUILD'),
                  up_axis=os.environ.get('PHYZOIC_IT_UP_AXIS'), num_envs=n, clips=motion.names,
                  native_executor=str(env.scene.backend.device),
                  state_tensor_device=str(env.robot.data.joint_pos.device), host_gui=not launcher.headless,
                  cuda_graph_heads=args.cuda_graph)
    report['legacy_substep_sync'] = os.environ.get('PHYZOIC_IT_LEGACY_SUBSTEP_SYNC') == '1'
    report['trajectory_interval_seconds'] = .02 if args.gui else .02 * args.record_every
    try:
        ids = torch.arange(n, device=args.device)
        frames = motion.clip_start[torch.arange(n, device=args.device) % len(motion.names)]
        if args.clip:
            frames[:] = motion.clip_start[motion.names.index(args.clip)]
        env.reset(ids, frames=frames)
        if args.cuda_graph:
            if not args.device.startswith('cuda'):
                raise ValueError('CUDA Graph requires a CUDA device.')
            from .graph import CapturedFunction
            mdp.obs = CapturedFunction(mdp.obs)
            mdp.reward = CapturedFunction(mdp.reward)
            mdp.termination = CapturedFunction(mdp.termination)
            motion.goal = CapturedFunction(motion.goal)
        if args.gui:
            from phyzoiclab.app.gui import prepare_gui_view
            from .gui import reveal_host_window
            gui_handle, report['gui_window'] = reveal_host_window()
            prepare_gui_view(launcher.app, env.sim, render_all_envs=n > 1, auto_focus=env.showcase_view is None)
            if env.showcase_view:
                from phyzoiclab.app.camera import set_camera_view
                eye, target = env.showcase_view.camera(int(frames[0]))
                camera_ref = set_camera_view(launcher.app, eye, target)
        if args.command == 'check':
            actual = env.state()
            target = motion.ref_state(frames)
            errors = [float((a - b).abs().max()) for a, b in zip(actual, target)]
            report['state_round_trip_max_abs'] = dict(zip(('position', 'rotation', 'linear_velocity', 'angular_velocity', 'joints', 'joint_velocities'), errors))
            B = basis(args.device)
            native = env.robot.data.body_state
            native_p = (native[..., :3] - env.scene.env_origins[:, None]) @ B
            native_R = B.T @ quat_to_mat(native[..., (6, 3, 4, 5)])
            bp, bR, bv, bw = kin.forward(*actual[:6])
            report['body_fk_position_max_m'] = float((bp - native_p).abs().max())
            report['body_fk_rotation_max_abs'] = float((bR - native_R).abs().max())
            report['body_fk_linear_velocity_max'] = float((bv - env.robot.data.body_link_lin_vel_w @ B).abs().max())
            report['body_fk_angular_velocity_max'] = float((bw - env.robot.data.body_ang_vel_w @ B).abs().max())
            if max(errors + [report[k] for k in report if k.startswith('body_fk_')]) > 2e-3:
                raise AssertionError(f'State/FK mismatch: {report}')
            # Verify masked reset leaves the other physical lanes untouched.
            if n > 1:
                before = [x.clone() for x in env.state()]
                env.reset(ids[:1], frames=frames[:1])
                report['masked_reset_other_lanes_max_abs'] = max(float((a[1:] - b[1:]).abs().max()) for a, b in zip(before, env.state()))
                if report['masked_reset_other_lanes_max_abs'] > 1e-5:
                    raise AssertionError('Masked reset changed another environment.')
            trace = []
            for _ in range(min(args.steps, 25)):
                out = env.step(torch.zeros(n, spec.num_joints, device=args.device))
                trace.append(out['s1'].cpu().tolist())
                if not torch.isfinite(out['s1']).all():
                    raise AssertionError('Non-finite native state.')
            report['native_policy_steps'] = min(args.steps, 25)
            report['physics_trace'] = trace
            # Force a timeout and prove replay receives the physical terminal state,
            # while the sampler itself exposes the next episode's reset state.
            env.eval_mode, env.max_episode_steps = False, 1
            env.randomize, env.reset_noise = False, False
            out = env.step(torch.zeros(n, spec.num_joints, device=args.device))
            if not bool(out['done'].all()) or not bool(out['cut'].all()):
                raise AssertionError('Timeout did not mark the replay boundary.')
            if not bool((env.ep_step == 0).all()):
                raise AssertionError('Timeout did not reset episode counters.')
            gap = (out['s1'] - env.pack(env.state())).abs().amax(dim=1)
            report['terminal_vs_reset_state_max_abs'] = gap.cpu().tolist()
            if not bool((gap > 1e-4).all()):
                raise AssertionError('Replay next state was replaced by a reset state.')
            report['status'] = 'passed'
        else:
            cfg = ck['args']
            from instanttrack.training.history import append_observation
            K, hist = cfg['goal_frames'], cfg['hist']
            temporal = cfg.get('holomotion_temporal', False)
            if temporal:
                from .holomotion_temporal import stamp_observation
                if args.cuda_graph:
                    raise ValueError('The temporal policy currently requires eager evaluation.')
            if profile == 'holomotion-v1.4.0':
                from .holomotion_v14 import make_holomotion_policy, load_onnx_actor
                policy = make_holomotion_policy(spec.joint_names, cfg).to(args.device)
            else:
                widths = lambda name: tuple(int(x) for x in cfg[name].split(','))
                policy = Policy(mdp.obs_dim, motion.goal_dim(K), spec.num_joints, hist=hist,
                                enc_hidden=widths('enc_hidden'), dec_hidden=widths('dec_hidden'),
                                ref_residual=cfg.get('ref_residual', 0.), experts=cfg.get('pi_experts', 1),
                                simba_arch=cfg.get('pi_simba', '')).to(args.device)
                if cfg.get('ref_residual', 0.) > 0:
                    policy.set_reference_action(mdp.default_q, env.alpha)
            policy.load_state_dict(ck['pi'])
            policy.eval()
            report.update(policy_profile=profile, policy_runtime='onnxruntime' if onnx_path else 'pytorch')
            if onnx_path:
                policy = load_onnx_actor(onnx_path, checkpoint, policy.to_native, temporal=temporal,
                                         joint=cfg.get('holomotion_joint', False))
                report['onnx'] = str(onnx_path)
            if args.cuda_graph:
                policy = CapturedFunction(policy)
            def observe():
                obs = env.observe()
                return stamp_observation(obs, env.ep_step) if temporal else obs

            history = observe()[:, None].expand(-1, hist, -1).clone()
            course_policy = None
            if getattr(args,'phase_policies',None):
                from .course_policy import CoursePolicy
                course_policy = CoursePolicy(args.phase_policies,env.terrain,env,motion,hist,K,args.device)
                report['policy_schedule'] = course_policy.sources
            total = torch.zeros(n, device=args.device)
            tracked = torch.zeros(n, device=args.device)
            joint_mse_sum = torch.zeros_like(tracked) if profile == 'holomotion-v1.4.0' and not args.loop else None
            terminal_height = torch.zeros(n, device=args.device)
            terminal_tilt = torch.zeros(n, device=args.device)
            episodes = 0
            preview_failures = 0
            reference = []
            trajectory = []
            contacts = []
            multi_trajectory, multi_reference = [], []
            preview_clips = {name: dict(completed=0, failed=0) for name in motion.names}
            rollout_start = time.perf_counter()
            for step in range(args.steps):
                clock = time.perf_counter()
                o = observe()
                history = append_observation(history, o, env.ep_step == 0)
                goal = motion.goal(env.f, K)
                proposed = course_policy(history,goal,step) if course_policy is not None else policy(history,goal)
                a = proposed.clamp(-20, 20)
                active = ~env.done_eval
                out = env.step(a)
                if not torch.isfinite(out['s1']).all():
                    raise AssertionError('The native rollout produced non-finite states.')
                ended = active & out['done']
                terminal_height[ended] = (env.state()[0][ended, 2] - motion.root_p[env.f[ended], 2]).abs()
                terminal_tilt[ended] = (env.state()[1][ended, 2, 2] - motion.root_R[env.f[ended], 2, 2]).abs()
                if joint_mse_sum is not None:
                    q_measured = unflatten_state(out['s1'])[4]
                    joint_mse_sum += torch.where(active, (q_measured - motion.q[env.f]).square().mean(-1), 0.)
                total += out['r'] * active
                tracked += active
                if args.gui or step % args.record_every == 0:
                    trajectory.append(out['s1'][0].cpu().tolist())
                    if env.parkour_sensors:
                        contacts.append(env.parkour_contacts[0].cpu().tolist())
                    if args.box_task:
                        contacts.append(env.step_contacts[0].cpu().tolist())
                    reference.append(int(env.f[0]))
                    if n > 1:
                        multi_trajectory.append(out['s1'].cpu().tolist())
                        multi_reference.append(env.f.cpu().tolist())
                if args.gui:
                    if env.showcase_view:
                        eye, target = env.showcase_view.camera(int(env.f[0]))
                        camera_ref = set_camera_view(launcher.app, eye, target, camera_ref=camera_ref)
                    # SimulationContext renders at its configured interval.
                    if step == 10 and gui_handle:
                        try:
                            from PIL import ImageGrab
                            ImageGrab.grab(window=gui_handle).save(run_dir / 'preview.png')
                            report['preview_image'] = str(run_dir / 'preview.png')
                        except OSError as error:
                            report['preview_capture_error'] = str(error)
                    time.sleep(max(0., .02 - (time.perf_counter() - clock)))
                if (step + 1) % 500 == 0:
                    print(f'[rollout] {step + 1} control steps, reference time {float(env.f[0] - frames[0]) * .02:.2f}s', flush=True)
                if bool(env.done_eval.all()):
                    if args.loop:
                        episodes += 1
                        preview_failures += int(env.failed_eval.any())
                        current = motion.names[int(motion.clip_id[frames[0]])]
                        preview_clips[current]['completed'] += int(not env.failed_eval.any())
                        preview_clips[current]['failed'] += int(env.failed_eval.any())
                        if args.all_clips:
                            next_clip = (int(motion.clip_id[frames[0]]) + 1) % len(motion.names)
                            frames[:] = motion.clip_start[next_clip]
                            print(f'[preview] {motion.names[next_clip]} (reset to reference start)', flush=True)
                        env.reset(ids, frames=frames)
                        history = observe()[:, None].expand(-1, hist, -1).clone()
                        continue
                    break
            expected_steps = (motion.clip_end[motion.clip_id[frames]] - frames).clamp(min=1)
            report.update(status='completed', checkpoint=str(args.checkpoint), iteration=ck['iteration'],
                          partial_rollout=bool((tracked < expected_steps).any()),
                          steps=tracked.cpu().tolist(), failed=env.failed_eval.cpu().tolist(),
                          expected_steps=expected_steps.cpu().tolist(),
                          tracked_seconds=(tracked * .02).cpu().tolist(),
                          mean_step_normalized_return=(total / (tracked.clamp(min=1) * MAX_STEP_REWARD)).cpu().tolist(),
                          terminal_height_error_m=terminal_height.cpu().tolist(),
                          terminal_tilt_error=terminal_tilt.cpu().tolist(),
                          step_limit_reached=not bool(env.done_eval.all()),
                          rollout_wall_seconds=time.perf_counter() - rollout_start,
                          normalized_return=(total / (expected_steps * MAX_STEP_REWARD)).cpu().tolist(),
                          trajectory=trajectory, reference_frames=reference)
            if args.box_task:
                report.update(box_task=motion.task, contact_names=env.box_contact_names, contacts=contacts)
            if env.parkour_sensors:
                report.update(terrain=env.terrain, contact_names=env.parkour_contact_names, contacts=contacts)
            if args.box_task or env.parkour_sensors:
                report['contact_substep_seconds']=env.dt
            if n > 1:
                report.update(trajectories=multi_trajectory, all_reference_frames=multi_reference)
            if not args.loop:
                report['clip_results'] = [dict(
                    clip=motion.names[int(motion.clip_id[frames[i]])],
                    expected_steps=int(expected_steps[i]), steps=int(tracked[i]),
                    failed=bool(env.failed_eval[i]),
                    completed=bool(env.done_eval[i] and not env.failed_eval[i]),
                    normalized_return=float(total[i] / (expected_steps[i] * MAX_STEP_REWARD)),
                    height_error_m=float(terminal_height[i]), tilt_error=float(terminal_tilt[i])) for i in range(n)]
            if joint_mse_sum is not None:
                for entry, rmse in zip(report['clip_results'], (joint_mse_sum / tracked.clamp(min=1)).sqrt().tolist()):
                    entry['joint_tracking_rmse_rad'] = rmse
            if args.loop:
                for field in ('normalized_return', 'mean_step_normalized_return', 'failed', 'partial_rollout',
                              'terminal_height_error_m', 'terminal_tilt_error'):
                    report.pop(field)
                report.update(status='preview_completed', repeated_episodes=episodes,
                              failed_preview_episodes=preview_failures,
                              preview_clips=preview_clips,
                              scope='Looping preview; use eval for uninterrupted clip scores.')
    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        if session is None:
            env.close()
        (run_dir / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('trajectory', 'reference_frames', 'physics_trace',
                                                               'trajectories', 'all_reference_frames', 'contacts')}, indent=2), flush=True)
