"""Build a reproducible training-source archive from explicit source and reference inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "Phyzoic-G1"
REQUIRED = (
    "README.md",
    "训练代码导读.md",
    "JointAttention-5090.md",
    "docs/代码审查与验证.md",
    "docs/文件清单.md",
    "learner/THIRD_PARTY_NOTICES.md",
    "deployment/holomotion_v14/runtime.patch",
    "sources/dodge_steps.json",
    "data/lafan1_g1/README.md",
    "data/g1_description/g1_29dof.xml",
    "data/g1_description/g1_29dof.kinematics.json",
    "data/g1_description/g1_29dof_rev_1_0.urdf",
    "data/motions_multiaction/manifest.json",
    "tests/fixtures/cpu_reference.json",
    "evaluation/config.yaml",
    "evaluation/walk1_subject1_04s_10s.npz",
    "evaluation/walk/walk1_subject1_04s_10s.csv",
)


def payload(root: Path) -> list[Path]:
    paths = {root / name for name in REQUIRED}
    for directory in ("scripts", "tests", "src", "learner/src", "deployment/holomotion_v14"):
        paths.update((root / directory).rglob("*.py"))
    assets = root / "data/g1_description"
    paths.update(
        p
        for p in assets.rglob("*")
        if p.is_file()
        and (p.suffix.lower() in {".stl", ".xml", ".urdf"} or p.name.upper().startswith("LICENSE"))
    )
    motions = root / "data/motions_multiaction"
    records = json.loads((motions / "manifest.json").read_text(encoding="utf-8"))["clips"]
    listed = set()
    for record in records:
        name = record["file"]
        if Path(name).name != name or not name.endswith(".csv") or name in listed:
            raise ValueError(f"Invalid reference manifest entry {name!r}")
        listed.add(name)
        path = motions / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Reference differs from manifest: {name}")
        paths.add(path)
    if listed != {p.name for p in motions.glob("*.csv")}:
        raise ValueError("Reference manifest and training CSV directory differ")
    for path in paths:
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Missing or external payload file: {path}")
    return sorted(paths, key=lambda path: path.relative_to(root).as_posix())


def build(root: Path, target: Path) -> None:
    if target.exists():
        raise FileExistsError(f"Choose a new archive name: {target}")
    files = payload(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / "package.zip"
        with ZipFile(staged, "w") as archive:
            for path in files:
                info = ZipInfo(f"{PREFIX}/{path.relative_to(root).as_posix()}", (2026, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6)
        with ZipFile(staged) as archive:
            if len(archive.namelist()) != len(files) or archive.testzip() is not None:
                raise ValueError("ZIP verification failed")
        staged.rename(target)
    print(
        f"{target} | {len(files)} files | {target.stat().st_size:,} bytes | SHA256 {hashlib.sha256(target.read_bytes()).hexdigest()}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(ROOT, parser.parse_args().output.resolve())
