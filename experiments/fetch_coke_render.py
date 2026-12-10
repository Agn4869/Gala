"""Render three ordered RGB views of the initial G1/fridge scene for LoFT."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from gala.simulation.fetch_coke_scene import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1-xml", type=Path, required=True)
    parser.add_argument("--revo2-mjcf-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    model = load_model(args.g1_xml, revo2_mjcf_dir=args.revo2_mjcf_dir)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = (1.1, 0, 0.85)
    camera.distance = 2.2
    camera.elevation = -12
    poses = []
    depths = []
    with mujoco.Renderer(model, width=352, height=256) as renderer:
        for i, azimuth in enumerate((115, 125, 135)):
            camera.azimuth = azimuth
            renderer.update_scene(data, camera=camera)
            Image.fromarray(renderer.render()).save(args.output_dir / f"{i:04d}.png")
            poses.append(np.array(renderer.scene.camera[0].pos, dtype=float))
            renderer.enable_depth_rendering()
            depths.append(renderer.render().copy())
            renderer.disable_depth_rendering()
    np.savez_compressed(args.output_dir / "ground_truth.npz",
                        camera_positions_m=np.stack(poses), depth_m=np.stack(depths))
    print(f"Rendered 3 ordered views to {args.output_dir}")


if __name__ == "__main__":
    main()
