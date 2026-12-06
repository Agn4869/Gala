"""Assemble the Windows single-G1 five-point playback kit from local assets."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
TRACKER = ROOT / "training/g1_tracker"
PIN = "ecbbf2d3cc1ceac9776416778658489907a73565"
LINKS = ["pelvis","left_wrist_yaw_link","right_wrist_yaw_link","left_ankle_roll_link","right_ankle_roll_link"]
VENDOR = """
LICENSE NOTICE
holoboxing/training/envs/control.py
holoboxing/evaluation/runtime/model_contract.py
holoboxing/evaluation/runtime/representation.py
holoboxing/training/tasks/combat/config/sandbag.py
holoboxing/training/tasks/combat/mdp/geometry.py
holoboxing/training/assets/robot_schema.json
holoboxing/training/configs/training.json
holomotion/src/motion_tracking/link_actor_packing.py
holomotion/src/motion_tracking/link_observation.py
holomotion/src/motion_tracking/link_fk.py
holomotion/src/training/reference_fk.py
holomotion/src/utils/torch_utils.py
""".split()


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src,dst)


def prepare_clip(path, out, schema):
    names = schema["robot"]["body_names"]
    joints = schema["robot"]["dof_names"]
    ids = [names.index(name) for name in LINKS]
    if schema["obs"]["target_fps"]!=50 or len(set(joints))!=29:
        raise ValueError("Incorrect source schema")
    with np.load(path,allow_pickle=False) as f:
        p = f["ref_global_translation"][:,ids]
        q = f["ref_global_rotation_quat"][:,ids][...,[3,0,1,2]]
        j = f["ref_dof_pos"][:2]
        if "metadata" in f and json.loads(f["metadata"].item())["motion_fps"] != 50:
            raise ValueError("Expected a 50 Hz source")
    if len(p)<6 or q.shape!=(len(p),5,4) or j.shape!=(2,29) or not all(np.isfinite(x).all() for x in (p,q,j)):
        raise ValueError("Invalid clip")
    np.testing.assert_allclose(np.linalg.norm(q,axis=-1),1,atol=1e-3)
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,pos=p,quat=q/np.linalg.norm(q,axis=-1,keepdims=True),links=LINKS,
                        initial_joint_pos=j,joint_names=joints,fps=50,source=path.name)


def prepare(up, target, robot, schema_path, walk, taichi):
    rev = subprocess.check_output(["git","-C",up,"rev-parse","HEAD"],text=True).strip()
    if rev!=PIN:
        raise ValueError("Wrong HoloMotion source revision")
    files = set(Path(name) for name in VENDOR)
    for path in tuple(files):
        for parent in path.parents:
            init = parent/"__init__.py"
            if (up/init).is_file():
                files.add(init)
    for path in files:
        copy(up/path,target/"vendor"/path)
    for f in ("replay.py","setup.cmd","run.cmd","README.md"):
        copy(ROOT/"experiments/v2_replay"/f,target/f)
    copy(ROOT / "gala/simulation/v2_runtime.py",target/"v2_runtime.py")
    xml = robot/"g1_29dof.xml"
    copy(xml,target/"robot"/xml.name)
    for elem in ET.parse(xml).findall(".//asset/mesh"):
        path = elem.attrib["file"]
        copy(robot/path,target/"robot"/path)
    for f in robot.rglob("LICENSE"):
        copy(f,target/"robot"/f.relative_to(robot))
    schema = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
    for name,path in (("walk",walk),("taichi",taichi)):
        prepare_clip(path,target/"clips"/(name+".npz"),schema)
    copy(up/"holoboxing/evaluation/frozen-model.json",target/"lower/frozen-model.json")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--stage",type=Path,required=True)
    p.add_argument("--lower",type=Path)
    p.add_argument("--robot",type=Path,default=TRACKER/"data/g1_description")
    p.add_argument("--schema",type=Path,default=TRACKER/"evaluation/config.yaml")
    p.add_argument("--walk",type=Path,default=TRACKER/"evaluation/walk1_subject1_04s_10s.npz")
    p.add_argument("--taichi",type=Path,default=ROOT/"motion_data/outputs/retarget/taichi_holding_ball_23s_36s/taichi_g1_v1_4_0.npz")
    p.add_argument("--output",type=Path)
    p.add_argument("--cpu-evidence",nargs=2,type=Path,metavar=("WALK","TAICHI"))
    args=p.parse_args()
    if args.stage.exists() and any(args.stage.iterdir()):
        p.error("--stage must be a new or empty directory")
    prepare(args.upstream,args.stage,args.robot,args.schema,args.walk,args.taichi)
    if args.lower:
        import hashlib
        manifest=json.loads((args.stage/"lower/frozen-model.json").read_text())
        for name,spec in manifest["files"].items():
            src=args.lower/name
            with src.open("rb") as f:
                h=hashlib.file_digest(f,"sha256").hexdigest()
            if h!=spec["sha256"]:
                raise ValueError(f"Unverified lower asset: {name}")
            copy(src,args.stage/"lower"/name)
    if args.output:
        if not args.lower or not args.cpu_evidence:
            p.error("Archive requires --lower and --cpu-evidence WALK TAICHI")
        for name,directory in zip(("walk","taichi"),args.cpu_evidence):
            report=json.loads((directory/"report.json").read_text(encoding="utf-8"))
            if report["clip"]!=name or report["provider"]!="CPUExecutionProvider":
                raise ValueError(f"Wrong reference run for {name}")
            for entry in ("report.json","tracking.csv","tracking.mp4"):
                copy(directory/entry,args.stage/"verified_cpu"/name/entry)
        with ZipFile(args.output,"x",compression=ZIP_DEFLATED) as z:
            for f in sorted(args.stage.rglob("*")):
                rel=f.relative_to(args.stage)
                if f.is_file() and not any(part in {"__pycache__","runs",".replay-venv"} for part in rel.parts):
                    z.write(f,"Gala-V2-Replay/"+rel.as_posix(),compress_type=ZIP_STORED if f.suffix==".onnx" else ZIP_DEFLATED)
        print(args.output.resolve())


if __name__=="__main__":
    main()
