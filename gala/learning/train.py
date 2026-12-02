"""Train a motion prior and supervised task planner using explicit NPZ splits."""
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset
from holoboxing.training.motion_prior import MotionPrior, PriorConfig, model_payload, load_prior
from gala.learning.data import load_dataset
from gala.learning.models import Planner, UpperPolicy, FORMAT


def fit(args):
    torch.manual_seed(args.seed)
    train_ref,train_obs = load_dataset(args.train,args.stage=="sl")
    val_ref,val_obs = load_dataset(args.val,args.stage=="sl")
    if Path(args.train).resolve()==Path(args.val).resolve():
        raise ValueError("train and validation must be separate clip-level splits")
    device = torch.device(args.device)
    if args.stage=="prior":
        mean=train_ref.mean(0)
        scale=train_ref.std(0,unbiased=False).clamp_min(1e-3)
        model=MotionPrior(mean,scale,PriorConfig()).to(device)
        train=TensorDataset(train_ref)
        val=TensorDataset(val_ref)
        def loss(batch):
            r=batch[0].to(device)
            return ((model(r)-r).square()).mean()
        def payload():
            return model_payload(model)
    else:
        if not args.prior:
            raise ValueError("--prior required for SL")
        prior,_=load_prior(args.prior,device=device,frozen=True)
        planner=Planner(train_obs.mean(0),train_obs.std(0,unbiased=False).clamp_min(1e-3)).to(device)
        model=UpperPolicy(planner,prior.decoder)
        train=TensorDataset(train_ref,train_obs)
        val=TensorDataset(val_ref,val_obs)
        def loss(batch):
            r,o=(a.to(device) for a in batch)
            with torch.no_grad():
                target=prior.encode(r)
            return (model(o)-r).square().mean()+0.1*(model.planner(o)-target).square().mean()
        def payload():
            return {"format":FORMAT,"planner":planner.state_dict(),"decoder":prior.decoder.state_dict()}
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr)
    best=float("inf")
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        for batch in DataLoader(train,batch_size=args.batch,shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            l=loss(batch)
            if not torch.isfinite(l):
                raise RuntimeError("nonfinite loss")
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            total=sum(float(loss(b))*len(b[0]) for b in DataLoader(val,batch_size=args.batch))
        score=total/len(val)
        print(f"epoch={epoch+1} val_loss={score:.8f}",flush=True)
        if score < best:
            best=score
            torch.save(payload(),out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prior","sl"])
    for name in ("train","val","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--prior")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--batch",type=int,default=256)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--seed",type=int,default=43)
    args=p.parse_args()
    if args.epochs<1 or args.batch<1 or args.lr<=0:
        p.error("positive training parameters required")
    fit(args)


if __name__=="__main__":
    main()
