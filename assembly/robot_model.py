"""Build the Doosan URDF + Robotiq 2F-85 assembly from the two local vendor trees."""

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .scene import ROBOT_XML

MODELS = ROBOT_XML.parent
DOOSAN = MODELS / "doosan-robot2/dsr_description2"
ARM = DOOSAN / "urdf/a0912.urdf"
STL = DOOSAN / "mujoco_models/a0912/assets"
HAND = MODELS / "mujoco_menagerie/robotiq_2f85/2f85.xml"
ROBOT_URDF = MODELS / "a0912_2f85.urdf"


def _arm():
    arm = ET.parse(ARM).getroot()
    # MuJoCo imports STL. Use Doosan's same-named, same-scale assets for each URDF mesh.
    for mesh in arm.iter("mesh"):
        file = STL / (Path(mesh.get("filename")).stem + ".stl")
        if not file.is_file():
            raise FileNotFoundError(file)
        mesh.set("filename", file.relative_to(MODELS).as_posix())
    ET.SubElement(ET.SubElement(arm, "mujoco"), "compiler", strippath="false", discardvisual="true")
    return arm


def _mjcf():
    arm = _arm()
    arm.find("mujoco/compiler").set("meshdir", str(MODELS))
    model = mj.MjModel.from_xml_string(ET.tostring(arm, encoding="unicode"))
    with tempfile.TemporaryDirectory() as folder:
        xml = Path(folder) / "arm.xml"
        mj.mj_saveLastXML(str(xml), model)
        imported = ET.parse(xml).getroot()

    robot = ET.parse(HAND).getroot()
    robot.set("model", "Doosan A0912 + Robotiq 2F-85")
    robot.find("compiler").attrib.pop("meshdir")
    robot.find("option").attrib.update(timestep=".0005", integrator="implicitfast")
    assets = robot.find("asset")
    # Use the vendor MJCF palette and passive damping only. The arm itself comes from the URDF.
    style = ET.parse(STL.parent / "a0912.xml")
    assets.remove(assets.find("material[@name='metal']"))
    for mesh in assets.findall("mesh"):
        mesh.set("file", (HAND.parent / "assets" / mesh.get("file")).relative_to(MODELS).as_posix())
    for mesh in imported.findall("asset/mesh"):
        mesh.set("file", (STL / Path(mesh.get("file")).name).relative_to(MODELS).as_posix())
        assets.append(mesh)
    assets.extend(style.findall("asset/material"))
    world = imported.find("worldbody")
    for geom in world.iter("geom"):
        ref = style.find(f".//geom[@mesh='{geom.get('mesh')}']")
        geom.attrib.update(group="1", density="0", material=ref.get("material"))
    hand = robot.find("worldbody")
    world.find(".//body[@name='link_6']").append(hand.find("body[@name='base_mount']"))
    robot.remove(hand)
    robot.insert(list(robot).index(robot.find("contact")), world)
    for i, kp in enumerate([6000, 6000, 4500, 3000, 3000, 3000]):
        name = f"joint_{i + 1}"
        joint = world.find(f".//joint[@name='{name}']")
        joint.set("damping", style.find(f".//joint[@name='{name}']").get("damping"))
        servo = ET.Element("position", name=name, joint=name, kp=str(kp), ctrlrange=joint.get("range"))
        robot.find("actuator").insert(i, servo)
    return robot


def _vec(x):
    return " ".join(f"{n:.12g}" for n in x)


def _rotation(quat):
    return Rotation.from_quat(np.roll(quat, -1))


def _origin(parent, xyz, rotation):
    ET.SubElement(parent, "origin", xyz=_vec(xyz), rpy=_vec(rotation.as_euler("xyz")))


def _joint(tree, parent, child, xyz, rotation, name=None):
    node = ET.SubElement(
        tree, "joint", name=name or child + "_fixed", type="revolute" if name else "fixed"
    )
    ET.SubElement(node, "parent", link=parent)
    ET.SubElement(node, "child", link=child)
    _origin(node, xyz, rotation)
    return node


def _urdf():
    """Tree for exchange and visualization. Only MJCF represents the passive closed linkages."""
    tree = _arm()
    tree.set("name", "a0912_2f85")
    tree.append(
        ET.Comment(
            "Gripper mimic, effort and rate are visualization approximations. Use MJCF for physics."
        )
    )
    hand = mj.MjModel.from_xml_path(str(HAND))
    source = ET.parse(HAND)
    pivots = np.zeros((hand.nbody, 3))
    for i in range(1, hand.nbody):
        b = hand.body(i)
        name = "robotiq_" + b.name
        link = ET.SubElement(tree, "link", name=name)
        parent = int(hand.body_parentid[i])
        upstream = "robotiq_" + hand.body(parent).name if parent else "link_6"
        rot = _rotation(hand.body_quat[i])
        hinge = hand.joint(int(hand.body_jntadr[i])) if hand.body_jntnum[i] else None
        if hinge is not None:
            pivots[i] = hinge.pos
        # URDF link frames live at the joint pivot, including the offset follower pivots.
        xyz = hand.body_pos[i] + rot.apply(pivots[i]) - pivots[parent]
        j = _joint(tree, upstream, name, xyz, rot, hinge.name if hinge is not None else None)
        if hinge is not None:
            ET.SubElement(j, "axis", xyz=_vec(hinge.axis))
            ET.SubElement(
                j,
                "limit",
                lower=str(hinge.range[0]),
                upper=str(hinge.range[1]),
                effort="5" if b.name == "right_driver" else "0",
                velocity="2",
            )
            if b.name != "right_driver":
                multiplier = {"coupler": "0", "follower": "-0.96"}.get(b.name.split("_", 1)[1], "1")
                ET.SubElement(j, "mimic", joint="right_driver_joint", multiplier=multiplier, offset="0")
        if hand.body_mass[i] > 0:
            inertial = ET.SubElement(link, "inertial")
            _origin(inertial, hand.body_ipos[i] - pivots[i], _rotation(hand.body_iquat[i]))
            ET.SubElement(inertial, "mass", value=str(hand.body_mass[i]))
            xx, yy, zz = hand.body_inertia[i]
            ET.SubElement(
                inertial, "inertia", ixx=str(xx), iyy=str(yy), izz=str(zz), ixy="0", ixz="0", iyz="0"
            )
        # Read raw mesh coordinates, not MuJoCo's recentered principal-axis mesh frame.
        for geom in source.findall(f".//body[@name='{b.name}']/geom"):
            node = ET.SubElement(link, "visual" if geom.get("class") == "visual" else "collision")
            geometry = ET.SubElement(node, "geometry")
            if "mesh" in geom.attrib:
                stl = HAND.parent / "assets" / (geom.get("mesh") + ".stl")
                _origin(node, -pivots[i], Rotation.identity())
                ET.SubElement(
                    geometry, "mesh", filename=stl.relative_to(MODELS).as_posix(), scale=".001 .001 .001"
                )
            else:
                pad = hand.geom(geom.get("name"))
                _origin(node, pad.pos - pivots[i], _rotation(pad.quat))
                ET.SubElement(geometry, "box", size=_vec(2 * pad.size))
    ET.SubElement(tree, "link", name="pinch")
    _joint(tree, "robotiq_base", "pinch", hand.site("pinch").pos, Rotation.identity())
    return tree


def render(tree):
    ET.indent(tree)
    return ET.tostring(tree, encoding="unicode") + "\n"


def generate():
    for path, tree in [(ROBOT_URDF, _urdf()), (ROBOT_XML, _mjcf())]:
        contents = render(tree)
        with tempfile.TemporaryDirectory(dir=MODELS) as directory:
            # Validate relative asset paths using the output directory as mesh root.
            tree.find(".//compiler").set("meshdir", str(MODELS))
            compiled = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
            generated = Path(directory) / path.name
            generated.write_text(contents, encoding="utf8")
            generated.replace(path)
        print(path.name, compiled.njnt, "joints", compiled.nu, "actuators")


if __name__ == "__main__":
    generate()
