"""Export the learned upper policy and verify CPU ONNX numerical parity."""
import argparse
from pathlib import Path
import numpy as np
import torch
from gala.learning.models import load_policy, OBS_DIM


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    import onnxruntime as ort
    model=load_policy(args.checkpoint)
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    example=model.planner.mean.unsqueeze(0)
    tmp=out.with_name(out.stem+".unverified.onnx")
    torch.onnx.export(model,example,str(tmp),input_names=["obs"],output_names=["target_pose"],
                      opset_version=17,dynamo=False)
    session=ort.InferenceSession(str(tmp),providers=["CPUExecutionProvider"])
    gen=torch.Generator().manual_seed(43)
    with torch.no_grad():
        for _ in range(8):
            sample=example+0.1*model.planner.scale*torch.randn(example.shape,generator=gen)
            expected=model(sample).numpy()
            actual=session.run(["target_pose"],{"obs":sample.numpy()})[0]
            if actual.shape!=(1,225) or not np.isfinite(actual).all():
                raise RuntimeError("invalid exported output")
            np.testing.assert_allclose(actual,expected,rtol=1e-3,atol=2e-4)
    tmp.replace(out)
    print(f"ONNX parity verified: {out} (1,{OBS_DIM}) -> (1,225)")


if __name__=="__main__":
    main()
