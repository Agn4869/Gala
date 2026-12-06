"""Select replay starts and reconstruct policy input in the original sampling order."""

import torch
from .history import stamped


class ReplayStarts:
    def __init__(self, args, system):
        self.args, self.buffer, self.motion = args, system.replay, system.motion
        self.mdp, self.unpack_state = system.mdp, system.unpack_state

    def sample(self, B: int):
        if self.args.no_sync:
            # fixed-size selection without reading the valid count on the host: stable-sort the valid
            # candidates first. If fewer than B qualify, the legacy sampler also returns tail frames.
            s, h, *w = self.buffer.sample_starts(
                2 * B,
                self.args.hist,
                self.args.horizon if self.args.anchored else 0,
                complete_history=self.args.holomotion_joint,
            )
            f = s["f"]
            ok = f + self.args.horizon <= self.motion.clip_end[self.motion.clip_id[f]]
            idx = torch.sort((~ok).to(torch.uint8), stable=True).indices[:B]
            return ({k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}) + tuple(
                {k: v[idx] for k, v in d.items()} for d in w
            )
        starts, hists, n = [], [], 0
        while n < B:
            s, h = self.buffer.sample_starts(
                2 * B, self.args.hist, complete_history=self.args.holomotion_joint
            )
            f = s["f"]
            ok = f + self.args.horizon <= self.motion.clip_end[self.motion.clip_id[f]]
            idx = ok.nonzero(as_tuple=False).squeeze(-1)[: B - n]
            starts.append({k: v[idx] for k, v in s.items()}), hists.append({k: v[idx] for k, v in h.items()})
            n += len(idx)
        cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}  # noqa: E731
        return cat(starts), cat(hists)

    @torch.no_grad()
    def history(self, h):
        states = self.unpack_state(h["s"])
        if self.args.holomotion_joint:
            current = self.mdp.current_features(states, h["a_prev"], h["f"])
            latest = self.mdp.future_features(states[1][:, -1], h["f"][:, -1])
            return current, latest
        obs = self.mdp.add_noise(self.mdp.obs(states, h["a_prev"], h["xi"], h["f"]))
        return stamped(obs, h["ep_step"], self.args.holomotion_temporal)
