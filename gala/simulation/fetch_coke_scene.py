"""Compose an external G1 MJCF with Gala's physical fridge geometry.

No third-party robot meshes or model weights are copied into Gala.
"""

from pathlib import Path
import xml.etree.ElementTree as ET


FRIDGE = Path(__file__).resolve().parents[2] / "assets/fetch_coke/fridge.xml"


def compose_xml(g1_xml: Path, fridge_xml: Path = FRIDGE) -> str:
    robot = ET.parse(g1_xml).getroot()
    fridge = ET.parse(fridge_xml).getroot()
    compiler = robot.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(robot, "compiler")
    compiler.set("meshdir", str((g1_xml.parent / compiler.get("meshdir", "")).resolve()))
    world = robot.find("worldbody")
    if world is None:
        raise ValueError("G1 MJCF has no worldbody")
    assets = robot.find("asset")
    if assets is None:
        assets = ET.SubElement(robot, "asset")
    ET.SubElement(assets, "texture", name="fetch_coke_tiles", type="2d", builtin="checker",
                  width="128", height="128", rgb1="0.27 0.31 0.36", rgb2="0.38 0.43 0.48")
    ET.SubElement(assets, "material", name="fetch_coke_floor_material", texture="fetch_coke_tiles",
                  texrepeat="5 5", texuniform="true")
    ET.SubElement(world, "geom", name="fetch_coke_floor", type="plane", size="0 0 0.05",
                  friction="1 0.005 0.0001", material="fetch_coke_floor_material")
    ET.SubElement(world, "light", name="fetch_coke_light", pos="0 -2 4", dir="0 0 -1",
                  directional="true")
    for body in fridge.find("worldbody"):
        world.append(body)
    # G1's standing keyframe predates the added hinge and can freejoint.
    for key in robot.findall("./keyframe/key"):
        if key.get("qpos") is not None:
            key.set("qpos", key.get("qpos") + " 0 1.45 0 0.933 1 0 0 0")
    return ET.tostring(robot, encoding="unicode")


def load_model(g1_xml: Path, fridge_xml: Path = FRIDGE):
    import mujoco

    return mujoco.MjModel.from_xml_string(compose_xml(g1_xml, fridge_xml))
