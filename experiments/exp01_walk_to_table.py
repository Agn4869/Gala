"""Evaluate an exported Gala policy in single-G1 MuJoCo; simulation only."""
import argparse
import json
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True)
    p.add_argument("--onnx",required=True)
    p.add_argument("--episodes",type=int,default=1)
    p.add_argument("--output",default="evaluation.json")
    args=p.parse_args()
    if args.episodes<1:
        p.error("positive episode count required")
    import onnxruntime as ort
    from gala.simulation.walk_reach import WalkReach
    env=WalkReach(args.config)
    session=ort.InferenceSession(args.onnx,providers=["CPUExecutionProvider"])
    results=[]
    for i in range(args.episodes):
        obs=env.reset()
        done=False
        while not done:
            ref=session.run(["target_pose"],{"obs":obs[None].astype(np.float32)})[0]
            obs,_,done,info=env.step(ref)
        results.append(info)
        print(json.dumps(info),flush=True)
    with open(args.output,"w",encoding="utf8") as f:
        json.dump(results,f,indent=2)
    if not all(r["success"] for r in results):
        raise SystemExit("Simulation acceptance failed")


if __name__=="__main__":
    main()
