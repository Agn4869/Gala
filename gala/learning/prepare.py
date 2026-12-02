"""Build prior/SL/AMP NPZ splits from 50 Hz, scene-ordered retargeted clips.

Manifest entries: {"clip":"path.npz","config":"scene.json","split":"train|val"}.
Each clip must contain qpos [T,nq], fps=50; use identical scene joint
conventions across splits. SL observations come from real frozen-lower
rollouts, not ideal reference states. No public dataset download is implied.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import mujoco
import torch
from gala.whole_body.gait import LINK_NAMES
from gala.simulation.walk_reach import WalkReach
from holoboxing.training.tasks.combat.mdp.geometry import encode_output


def encode(pos,quat,future_pos,future_quat):
    vals=[torch.as_tensor(x,dtype=torch.float32).unsqueeze(0)
          for x in (pos,quat,future_pos,future_quat)]
    return encode_output(*vals)[0].numpy()


def collect(clip,config):
    env=WalkReach(config)
    with np.load(clip,allow_pickle=False) as f:
        qs=np.asarray(f["qpos"],dtype=np.float64)
        fps=float(f["fps"])
    if qs.ndim!=2 or qs.shape[1]!=env.model.nq or len(qs)<6 or fps!=50 or not np.isfinite(qs).all():
        raise ValueError("clip must be finite 50 Hz scene-ordered qpos [T,nq], T>=6")
    data=mujoco.MjData(env.model)
    positions,quats,styles=[],[],[]
    for i,q in enumerate(qs):
        data.qpos[:]=q
        mujoco.mj_normalizeQuat(env.model,data.qpos)
        if not np.allclose(data.qpos,q,atol=1e-4):
            raise ValueError("reference contains non-unit root quaternion")
        data.qvel[:]=0
        if i>0:
            mujoco.mj_differentiatePos(env.model,data.qvel,.02,qs[i-1],q)
        mujoco.mj_forward(env.model,data)
        positions.append(data.xpos[env.bodies].copy())
        quats.append(data.xquat[env.bodies].copy())
        r=data.xmat[env.root].reshape(3,3)
        v=np.zeros(6)
        mujoco.mj_objectVelocity(env.model,data,mujoco.mjtObj.mjOBJ_BODY,env.root,v,1)
        styles.append(np.concatenate((q[env.qidx]-env.nominal,data.qvel[env.vidx],v[:3],r.T@np.array([0.,0.,-1.]))))
    positions,quats,styles=map(np.asarray,(positions,quats,styles))
    prior=[encode(positions[i],quats[i],positions[i+1:i+6],quats[i+1:i+6]) for i in range(len(qs)-5)]
    amp=np.concatenate((styles[1:-1],styles[2:]),axis=1)
    obs=env.reset(qs[0])
    observed,targets=[],[]
    for i in range(len(qs)-5):
        p,q=env.measured()
        ref=encode(p[0].cpu().numpy(),q[0].cpu().numpy(),positions[i+1:i+6],quats[i+1:i+6])
        next_obs,_,done,info=env.step(ref)
        if info["fall"] or info["collision"]:
            break
        observed.append(obs)
        targets.append(ref)
        obs=next_obs
        if done:
            break
    if not observed:
        raise RuntimeError(f"no usable measured-state samples from {clip}")
    print(f"{clip}: prior={len(prior)} SL={len(observed)} AMP={len(amp)}",flush=True)
    return dict(prior=np.asarray(prior),obs=np.asarray(observed),reference=np.asarray(targets),amp=amp)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    manifest=Path(a.manifest).resolve()
    entries=json.loads(manifest.read_text(encoding="utf8"))
    root=manifest.parent
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    splits={"train":[],"val":[]}
    seen=set()
    for item in entries:
        clip=(root/item["clip"]).resolve()
        config=(root/item["config"]).resolve()
        split=item["split"]
        if split not in splits or clip in seen:
            raise ValueError("invalid split or duplicate source clip")
        seen.add(clip)
        splits[split].append((clip,config))
    if any(not v for v in splits.values()):
        raise ValueError("nonempty independent train/val clip splits required")
    for split,items in splits.items():
        data=[collect(clip,config) for clip,config in items]
        def cat(key): return np.concatenate([d[key] for d in data]).astype(np.float32)
        np.savez_compressed(out/f"prior_{split}.npz",reference=cat("prior"))
        np.savez_compressed(out/f"sl_{split}.npz",obs=cat("obs"),reference=cat("reference"))
        np.savez_compressed(out/f"amp_{split}.npz",amp=cat("amp"))


if __name__=="__main__":
    main()
