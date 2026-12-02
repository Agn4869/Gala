"""Single-environment PPO+AMP reference trainer; simulation only.

Raw Gaussian samples define PPO log probabilities. The frozen decoder
normalizes each sample onto the sphere before the physical environment.
This is an initial correctness implementation, not upstream batched RSL-RL.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from gala.learning.models import load_policy, FORMAT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("config","checkpoint","expert","output"):
        p.add_argument("--"+key,required=True)
    p.add_argument("--updates",type=int,default=100)
    p.add_argument("--steps",type=int,default=512)
    p.add_argument("--seed",type=int,default=43)
    p.add_argument("--amp-weight",type=float,default=.02)
    args=p.parse_args()
    if args.updates<1 or args.steps<32 or args.amp_weight<0:
        p.error("invalid rollout settings")
    from gala.simulation.walk_reach import WalkReach
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    env=WalkReach(args.config)
    device=env.device
    model=load_policy(args.checkpoint,device)
    actor=model.planner
    critic=nn.Sequential(nn.Linear(75,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,1)).to(device)
    disc=nn.Sequential(nn.Linear(128,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,1)).to(device)
    log_std=nn.Parameter(torch.full((32,),-2.3,device=device))
    opt=torch.optim.Adam([*actor.parameters(),*critic.parameters(),log_std],lr=3e-4)
    dopt=torch.optim.Adam(disc.parameters(),lr=3e-4)
    with np.load(args.expert,allow_pickle=False) as f:
        expert=np.asarray(f["amp"],dtype=np.float32)
    if expert.ndim!=2 or expert.shape[1]!=128 or len(expert)<2 or not np.isfinite(expert).all():
        raise ValueError("expert amp must contain paired [N,128] features")
    expert=torch.as_tensor(expert,device=device)
    mean=expert.mean(0)
    scale=expert.std(0,unbiased=False).clamp_min(.01)
    def T(x): return torch.as_tensor(np.asarray(x),dtype=torch.float32,device=device)
    def value(o): return critic((o-actor.mean)/actor.scale).squeeze(-1)
    def distribution(o): return Normal(actor(o),log_std.clamp(-4.,0.).exp())
    def logits(x): return disc((x-mean)/scale).squeeze(-1)
    obs=env.reset()
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    for update in range(args.updates):
        O,A,L,V,R,D,S=[],[],[],[],[],[],[]
        successes=0
        for _ in range(args.steps):
            with torch.no_grad():
                o=T(obs[None])
                dist=distribution(o)
                a=dist.sample()
                logp=dist.log_prob(a).sum(-1).item()
                v=value(o).item()
                ref=model.decoder(a)[0].cpu().numpy()
            style=env.style()
            next_obs,reward,done,info=env.step(ref)
            pair=np.concatenate((style,env.style()))
            with torch.no_grad():
                # Nonnegative bounded logistic imitation reward.
                amp=torch.nn.functional.softplus(logits(T(pair[None]))).clamp(max=5).item()
            O.append(obs); A.append(a[0].cpu().numpy()); L.append(logp); V.append(v)
            R.append(reward+args.amp_weight*amp); D.append(float(done)); S.append(pair)
            successes+=int(info["success"])
            obs=env.reset() if done else next_obs
        with torch.no_grad():
            last=value(T(obs[None])).item()
        adv=np.zeros(args.steps,dtype=np.float32)
        g=0.
        for i in reversed(range(args.steps)):
            nxt=last if i==args.steps-1 else V[i+1]
            alive=1-D[i]
            delta=R[i]+.99*nxt*alive-V[i]
            g=delta+.99*.95*alive*g
            adv[i]=g
        o,a,lp,ret,ad=T(O),T(A),T(L),T(adv+np.asarray(V)),T(adv)
        ad=(ad-ad.mean())/ad.std(unbiased=False).clamp_min(1e-6)
        style=T(S)
        for _ in range(4):
            for ix in np.array_split(rng.permutation(args.steps),max(1,int(np.ceil(args.steps/128)))):
                i=torch.as_tensor(ix,device=device)
                d=distribution(o[i])
                ratio=(d.log_prob(a[i]).sum(-1)-lp[i]).exp()
                loss=-torch.minimum(ratio*ad[i],ratio.clamp(.8,1.2)*ad[i]).mean()
                loss+=.5*(value(o[i])-ret[i]).square().mean()-.001*d.entropy().sum(-1).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite PPO loss")
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_([*actor.parameters(),*critic.parameters(),log_std],1.)
                opt.step()
                e=expert[torch.randint(len(expert),(len(ix),),device=device)]
                dl=(torch.nn.functional.softplus(-logits(e)).mean()+torch.nn.functional.softplus(logits(style[i])).mean())
                if not torch.isfinite(dl):
                    raise RuntimeError("nonfinite discriminator loss")
                dopt.zero_grad(); dl.backward(); nn.utils.clip_grad_norm_(disc.parameters(),1.); dopt.step()
        torch.save({"format":FORMAT,"planner":actor.state_dict(),"decoder":model.decoder.state_dict()},out)
        print(f"update={update+1} reward={np.mean(R):.5f} successes={successes}",flush=True)


if __name__=="__main__":
    main()
