"""Single-G1, five-link reference tracking with the published V2 ONNX and MuJoCo."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor"))
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import cv2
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


def initialize(model, data, clip, names):
    src_names = clip["joint_names"].tolist()
    joint_ids = [model.joint(name).id for name in names]
    qadr = model.jnt_qposadr[joint_ids]
    vadr = model.jnt_dofadr[joint_ids]
    root = model.joint("floating_base_joint").id
    rq = model.jnt_qposadr[root]
    rv = model.jnt_dofadr[root]
    order = [src_names.index(name) for name in names]
    init = np.tile(model.qpos0, (2, 1))
    init[:, rq:rq+3] = clip["pos"][:2, 0]
    init[:, rq+3:rq+7] = clip["quat"][:2, 0]
    init[:, qadr] = clip["initial_joint_pos"][:, order]
    data.qpos[:] = init[0]
    mj.mj_differentiatePos(model, data.qvel, POLICY_DT, init[0], init[1])
    mj.mj_forward(model, data)
    return qadr, vadr, rv


def draw_frame(renderer, camera, data, actual, goal):
    camera.lookat[:] = (actual[0, 0], actual[0, 1], .71)
    renderer.update_scene(data, camera=camera)
    sc = renderer.scene
    for points, radius, color in ((goal, .032, [1., .35, .04, .88]), (actual, .021, [.0, .84, 1., 1.])):
        for p in points:
            g = sc.geoms[sc.ngeom]
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, radius), p, np.eye(3).ravel(), np.array(color, np.float32))
            sc.ngeom += 1
    frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
    cv2.putText(frame, "Orange: target   Cyan: measured", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 2)
    mean_cm = 100 * np.linalg.norm(actual-goal, axis=1).mean()
    cv2.putText(frame, f"{data.time:.2f} s     Mean error {mean_cm:.1f} cm", (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX, .60, (255,255,255), 1)
    return frame


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    bundle = ROOT / "lower"
    network = LowerSession(verify_model(bundle), args.device)
    names = network.metadata["joint_names"].split(",")
    cfg = bundle / "config.yaml"
    xml = ROOT / "robot/g1_29dof.xml"
    gains = yaml.safe_load(cfg.read_text(encoding="utf-8"))["robot"]["actuators"]["all_joints"]
    scene_xml = scene(xml, names, gains)
    model = mj.MjModel.from_xml_string(scene_xml)
    data = mj.MjData(model)
    # FK 解析器按 MJCF 的 actuator 列表取关节，必须与物理引擎读取同一棵树。
    with tempfile.TemporaryDirectory() as scratch:
        fk_xml = Path(scratch) / "scene.xml"
        fk_xml.write_text(scene_xml, encoding="utf-8")
        controller = FrozenHoloMotionV2Controller(config_path=cfg, lower_session=network, robot_file_path=fk_xml,
            batch_size=1, scene_joint_names=names, device="cpu")
    controller.reset()
    with np.load(ROOT / "clips" / (args.clip + ".npz"), allow_pickle=False) as f:
        clip = dict(f)
    if tuple(clip["links"]) != LINKS or float(clip["fps"]) != 50:
        raise ValueError("Reference link order or control rate mismatch")
    pos, quat = clip["pos"], clip["quat"]
    qadr, vadr, rv = initialize(model, data, clip, names)
    ids = [model.body(name).id for name in LINKS]
    kp, kd = [np.array(controller.module.metadata[key].split(","), dtype=float) for key in ("joint_stiffness", "joint_damping")]
    out = args.output or ROOT / "runs" / (args.clip + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output: {out.resolve()}", flush=True)
    renderer = mj.Renderer(model, height=600, width=800)
    camera = mj.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 2.6, 120, -12
    video = cv2.VideoWriter(str(out / "tracking.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25., (800,600))
    window_count = len(pos) - 5
    n = min(window_count, args.steps or window_count)
    errors = []
    angular_errors = []
    reason = "clip_end" if n == window_count else "step_limit"
    def tensor(a):
        return torch.tensor(a, dtype=torch.float32).unsqueeze(0)
    try:
        if not video.isOpened():
            raise RuntimeError("OpenCV could not open the MP4 writer")
        with (out / "tracking.csv").open("x", newline="") as f:
            log = csv.writer(f)
            log.writerow(["frame","time_s","pelvis_height_m",*[name+"_error_m" for name in LINKS],
                         *[name+"_angle_deg" for name in LINKS]])
            for t in range(n):
                # 只在初始化读取两个全身姿态。此后关节状态、角速度均来自 MuJoCo。
                # 五点保留片段的世界系锚点，误差也在同一固定世界系计算。
                target = controller(reference_position_w=tensor(pos[t+1:t+6]), reference_quaternion_wxyz=tensor(quat[t+1:t+6]),
                    current_reference_root_position_w=tensor(pos[t,0]), reference_root_height=tensor(pos[t,0,2:3]),
                    robot_root_quaternion_wxyz=tensor(data.xquat[ids[0]]), robot_root_angular_velocity_b=tensor(data.qvel[rv+3:rv+6]),
                    robot_joint_position=tensor(data.qpos[qadr]), robot_joint_velocity=tensor(data.qvel[vadr]))[0].numpy()
                for _ in range(SUBSTEPS):
                    data.ctrl[:] = np.clip(kp*(target-data.qpos[qadr])-kd*data.qvel[vadr], *model.actuator_ctrlrange.T)
                    mj.mj_step(model, data)
                # mj_step 后刷新派生位姿，严格用 t+1 的测量对比 t+1 的参考。
                mj.mj_forward(model, data)
                actual = data.xpos[ids]
                if not np.isfinite(data.qvel).all() or not np.isfinite(actual).all() or not np.isclose(data.time,(t+1)*POLICY_DT):
                    raise RuntimeError(f"Invalid physical state at frame {t+1}")
                goal = pos[t+1]
                err = np.linalg.norm(actual-goal, axis=1)
                dot = np.sum(data.xquat[ids] * quat[t+1], axis=1)
                angle = np.rad2deg(2*np.arccos(np.clip(np.abs(dot),0,1)))
                errors.append(err)
                angular_errors.append(angle)
                log.writerow([t+1, data.time, actual[0,2], *err, *angle])
                fall = actual[0,2] < .45 or data.xmat[ids[0],8] < .5
                if t % 2 == 0 or fall:
                    video.write(draw_frame(renderer,camera,data,actual,goal))
                if fall:
                    reason = "fall"
                    break
                if (t+1) % 50 == 0:
                    print(f"{t+1}/{n} ticks, five-point mean {err.mean():.3f} m", flush=True)
    finally:
        video.release()
        renderer.close()
    report = dict(clip=args.clip, provider=network.provider, steps=len(errors), available_steps=window_count,
                  stop_reason=reason, simulated_seconds=data.time, mean_error_m=np.mean(errors),
                  mean_error_by_link_m=dict(zip(LINKS,np.mean(errors,axis=0))),
                  mean_angle_by_link_deg=dict(zip(LINKS,np.mean(angular_errors,axis=0))), video="tracking.mp4")
    print(json.dumps(report,indent=2),flush=True)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    if args.open_video and os.name=="nt":
        os.startfile(out/"tracking.mp4")
    return 2 if reason=="fall" else 0


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", choices=["walk","taichi"], default="walk")
    parser.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    parser.add_argument("--steps",type=int)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--open-video",action="store_true")
    args=parser.parse_args()
    if args.steps is not None and args.steps<1:
        parser.error("--steps must be positive")
    sys.exit(run(args))
