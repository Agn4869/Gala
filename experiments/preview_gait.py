"""Export a synthetic standing-to-walk-to-stop trajectory, not physics."""
import argparse
import csv
from pathlib import Path

from gala.navigation.goal import MotionCommand
from gala.whole_body.gait import DT, LINK_NAMES, FivePointGait, LinkPose

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("gait_preview.csv"))
    args = parser.parse_args()
    q = (1.,0.,0.,0.)
    # Synthetic geometry for inspecting the generator only, not a G1 pose.
    points = [(0.,0.,.8),(0.,.25,.55),(0.,-.25,.55),(0.,.1,.05),(0.,-.1,.05)]
    gait = FivePointGait(tuple(LinkPose(p,q) for p in points))
    with args.output.open("w",newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s","link","x","y","z","qw","qx","qy","qz"])
        for i in range(250):
            t = i*DT
            command = MotionCommand(.2 if t<2 else 0.,0.,"preview")
            for name, pose in zip(LINK_NAMES,gait.poses()):
                writer.writerow([t,name,*pose.position,*pose.quaternion])
            gait.advance(command)
    print(f"Reference only (no physics): {args.output}")


if __name__ == "__main__":
    main()
