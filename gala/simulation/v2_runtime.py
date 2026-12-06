"""Shared frozen lower and G1 scene for task learning and replay."""
from pathlib import Path
import sys
import json
import hashlib
import os
import re
import tempfile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import torch
import onnxruntime as ort
import yaml
from holoboxing.training.envs.control import FrozenHoloMotionV2Controller

LINKS = ("pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link", "left_ankle_roll_link", "right_ankle_roll_link")
POLICY_DT = .02
SUBSTEPS = 10


def verify_model(bundle):
    manifest = json.loads((bundle / "frozen-model.json").read_text(encoding="utf-8"))
    for name, spec in manifest["files"].items():
        digest = hashlib.sha256()
        with (bundle / name).open("rb") as reader:
            for block in iter(lambda: reader.read(4 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != spec["sha256"]:
            raise ValueError(f"V2 asset failed SHA-256 verification: {name}")
    return bundle / manifest["model"]


class LowerSession:
    """Single-agent raw ONNX. Host observations allow the same loop on CPU and CUDA."""
    batch_size = 1

    def __init__(self, model, backend):
        provider = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}[backend]
        if backend == "cuda" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"{provider} unavailable in {sys.executable}: {ort.get_available_providers()}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(6, os.cpu_count() or 1)
        print(f"Loading {model.name} with {provider} ...", flush=True)
        self.session = ort.InferenceSession(str(model), options, providers=[provider])
        self.session.disable_fallback()
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"Failed to initialize {provider}: {self.session.get_providers()}")
        self.provider = provider
        self.metadata = self.session.get_modelmeta().custom_metadata_map

    def __call__(self, observation, cache, step):
        result = self.session.run(["actions", "present_key_values"], {
            "obs": observation.numpy(), "past_key_values": cache.numpy(), "step_idx": step.numpy()})
        return tuple(torch.from_numpy(value) for value in result)


def resolve_value(table, name):
    values = [v for pattern, v in table.items() if re.fullmatch(pattern, name)]
    if len(values) != 1:
        raise ValueError(f"Expected one actuator setting for {name}")
    return float(values[0])


def scene(xml, joint_names, gains):
    robot = ET.parse(xml).getroot()
    # Resolve assets against the packaged XML regardless of the launch directory.
    robot.find("compiler").set("meshdir", str(xml.parent))
    ET.SubElement(robot, "option", timestep=str(POLICY_DT / SUBSTEPS), integrator="implicitfast")
    vis = ET.SubElement(robot, "visual")
    ET.SubElement(vis, "global", offwidth="800", offheight="600")
    assets = robot.find("asset")
    ET.SubElement(assets, "texture", name="tiles", type="2d", builtin="checker", width="128", height="128",
                  rgb1=".23 .27 .32", rgb2=".30 .34 .39")
    ET.SubElement(assets, "material", name="floor_tiles", texture="tiles", texrepeat="2 2", texuniform="true")
    world = robot.find("worldbody")
    ET.SubElement(world, "geom", name="ground", type="plane", size="0 0 .1", material="floor_tiles",
                  friction="1 .005 .0001", contype="2", conaffinity="1")
    ET.SubElement(world, "light", pos="0 -2 4", dir="0 .3 -1", directional="true")
    # 同一腕部和踝部总成内的壳体在正常姿态下互相重叠。保留其他自碰撞及地面接触。
    contact = ET.SubElement(robot, "contact")
    for side in ("left", "right"):
        for proximal, distal in (("knee_link", "ankle_roll_link"), ("wrist_roll_link", "rubber_hand")):
            ET.SubElement(contact, "exclude", body1=f"{side}_{proximal}", body2=f"{side}_{distal}")
    motors = ET.SubElement(robot, "actuator")
    for name in joint_names:
        joint = world.find(f".//joint[@name='{name}']")
        limit = resolve_value(gains["effort_limit_sim"], name)
        joint.set("armature", str(resolve_value(gains["armature"], name)))
        joint.set("actuatorfrcrange", f"{-limit} {limit}")
        ET.SubElement(motors, "motor", name=name, joint=name, ctrllimited="true", ctrlrange=f"{-limit} {limit}")
    return ET.tostring(robot, encoding="unicode")


def load_plant(kit: Path, device: str):
    """Build the same 29-joint plant and frozen V2 for replay and task control."""
    bundle = kit / "lower"
    network = LowerSession(verify_model(bundle), device)
    names = network.metadata["joint_names"].split(",")
    cfg = bundle / "config.yaml"
    xml = kit / "robot/g1_29dof.xml"
    gains = yaml.safe_load(cfg.read_text(encoding="utf-8"))["robot"]["actuators"]["all_joints"]
    scene_xml = scene(xml, names, gains)
    model = mj.MjModel.from_xml_string(scene_xml)
    # FK 解析器按 MJCF 的 actuator 列表取关节，必须与物理引擎读取同一棵树。
    with tempfile.TemporaryDirectory() as scratch:
        fk_xml = Path(scratch) / "scene.xml"
        fk_xml.write_text(scene_xml, encoding="utf-8")
        controller = FrozenHoloMotionV2Controller(config_path=cfg, lower_session=network, robot_file_path=fk_xml,
            batch_size=1, scene_joint_names=names, device="cpu")
    controller.reset()
    return model, controller, names
