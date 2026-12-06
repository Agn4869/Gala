"""Weight/optimizer persistence. Numbered snapshots carry weights, last.pt carries a resumable update."""

import os
import time
import torch


def restore(args, wm, pi, critic, pi_avg, opt_wm, opt_pi, opt_v):
    dev = args.device
    start_it, wall_offset, sim_steps = 0, 0.0, 0
    if args.resume:
        ck = torch.load(args.resume, map_location=dev)
        if (
            ck["args"].get("policy_profile", "instanttrack") != args.policy_profile
            or ck["args"].get("holomotion_temporal", False) != args.holomotion_temporal
            or ck["args"].get("holomotion_joint", False) != args.holomotion_joint
        ):
            raise ValueError("Resume requires the same policy profile as the checkpoint.")
        wm.load_state_dict(ck["wm"])
        pi.load_state_dict(ck.get("pi_live", ck["pi"]))
        critic.load_state_dict(ck["critic"])
        if pi_avg is not None:
            pi_avg.module.load_state_dict(ck["pi"])
            pi_avg.n_averaged.fill_(1)
        opt_wm.load_state_dict(ck["opt_wm"])
        opt_pi.load_state_dict(ck["opt_pi"])
        opt_v.load_state_dict(ck["opt_v"])
        start_it, wall_offset, sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]
        del ck
    elif args.initialize_from:
        source_ck = torch.load(args.initialize_from, map_location=dev)
        if args.sim_backend == "phyzoic" and not args.box_task:
            from phyzoic_instanttrack.platform_tracking import active as platform_feedback_active
        if args.sim_backend == "phyzoic" and not args.box_task and platform_feedback_active():
            from phyzoic_instanttrack.platform_tracking import transfer_weights

            transfer_weights(wm, pi, source_ck)
        else:
            wm.load_state_dict(source_ck["wm"])
            pi.load_state_dict(source_ck["pi"])
        if pi_avg is not None:
            pi_avg.module.load_state_dict(pi.state_dict())
            pi_avg.n_averaged.fill_(1)
        del source_ck
    return start_it, wall_offset, sim_steps


def save(args, system, it: int, t_start: float, sim_steps: int) -> None:
    ck = {"wm": system.wm.state_dict(), "pi": system.pi_avg.module.state_dict() if system.pi_avg is not None else system.pi.state_dict(), "pi_live": system.pi.state_dict(), "critic": system.critic.state_dict(), "opt_wm": system.opt_wm.state_dict(),
          "opt_pi": system.opt_pi.state_dict(), "opt_v": system.opt_v.state_dict(), "iteration": it + 1,
          "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
          "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
    last = os.path.join(args.log_dir, "last.pt")
    torch.save(ck, last + ".tmp")
    os.replace(last + ".tmp", last)
    small = {
        k: ck[k] for k in ("pi", "pi_live", "wm", "iteration", "wall_time", "sim_steps", "args", "saved_at")
    }
    path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
    torch.save(small, path + ".tmp")
    os.replace(path + ".tmp", path)
