"""Task catalog and MJCF composition. Source models remain read-only."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROBOT_XML = ROOT / "models/a0912_2f85_from_urdf.xml"
DECK = 0.12
DT = 0.1
HEIGHT, WIDTH = 256, 320
MARKER_OFFSET = 0.069
GRAVITIES = {"earth": (0.0, 0.0, -9.81), "zero": (0.0, 0.0, 0.0)}


def run_root(root, gravity):
    """Keep zero-g recordings, reports and checkpoints separate even for a custom root."""
    if gravity == "zero":
        return (root or Path("runs")) / "zero_g"
    return root or Path("runs/lab")


@dataclass(frozen=True)
class Task:
    prompt: str
    # Half-extents of lower part in x/y, height of base, rim height, radial clearance, tolerances.
    x: float
    y: float
    base: float
    rim: float
    gap: float
    xy_tol: float
    angle_deg: float

    @property
    def pinch_height(self):
        return DECK + self.base + 0.019


TASKS = {
    "pick_place": Task(
        "A 위성의 블록을 B 위성의 표시 위치에 놓아 줘", 0.021, 0.021, 0.021, 0, 0, 0.015, 12
    ),
    "peg_in_hole": Task(
        "A 위성의 사각 핀을 B 위성의 구멍에 삽입해 줘", 0.009, 0.009, 0.030, 0.025, 0.003, 0.003, 5
    ),
    "part_fit": Task(
        "A 위성의 커넥터를 B 위성의 직사각형 슬롯에 끼워 줘",
        0.025,
        0.010,
        0.024,
        0.019,
        0.0035,
        0.0035,
        4,
    ),
    "panel_mount": Task(
        "A 위성의 태양광 패널을 B 위성의 프레임에 장착해 줘",
        0.0415,
        0.050,
        0.001646,
        0.006,
        0.004,
        0.004,
        3,
    ),
    "satellite_join": Task(
        "A 위성 본체를 들어 B 위성 상단의 결합 지그에 안착시켜 줘",
        0.0555,
        0.0555,
        0.1135,
        0.018,
        0.005,
        0.005,
        4,
    ),
    "module_dock": Task(
        "A 위성의 소형 위성 모듈을 B 위성의 결합부에 안착시켜 줘",
        0.045,
        0.045,
        0.075,
        0.014,
        0.005,
        0.005,
        4,
    ),
}


def layout(split, index):
    """Split by non-overlapping platform X ranges. Seeds are paired across policies."""
    if split not in ("train", "val", "test") or not 0 <= index < 100_000:
        raise ValueError((split, index))
    rng = np.random.default_rng([2411, ("train", "val", "test").index(split), index])
    positions = np.array([[0.60, -0.145, DECK], [0.60, 0.145, DECK]])
    lo, hi = {"train": (0, 0.025), "val": (0.027, 0.031), "test": (0.033, 0.042)}[split]
    positions[:, 0] += rng.uniform(lo, hi, 2) * rng.choice([-1, 1], 2)
    positions[:, 1] += rng.uniform(-0.025, 0.025, 2)
    return positions


def vec(values):
    return " ".join(map(str, values))


def box(body, pos, half, color, **kw):
    return ET.SubElement(
        body, "geom", type="box", pos=vec(pos), size=vec(half), rgba=color + " 1", solref=".004 1", **kw
    )


STEEL = ".50 .58 .63"
GOLD = ".9 .54 .08"
BLUE = ".13 .24 .42"
VIS = {"contype": "0", "conaffinity": "0", "mass": "0"}


def platform(world, task, dest):
    name = "B" if dest else "A"
    b = ET.SubElement(world, "body", name=name, mocap="true")
    join = task == TASKS["satellite_join"]
    if join and dest:
        box(b, (0, 0, -0.00325), (0.091, 0.091, 0.00325), STEEL, name="B_deck")
    else:
        box(b, (0, 0, -0.005), (0.091, 0.091, 0.005), STEEL, name=name + "_deck")
        box(b, (0, 0, -0.062), (0.080, 0.080, 0.051), BLUE)
        for i in (-1, 1):
            for j in (-1, 1):
                box(b, (0.084 * i, 0.084 * j, -0.065), (0.006, 0.006, 0.055), STEEL)
    box(
        b,
        (0.079 if join else MARKER_OFFSET, 0, 0.0003),
        (0.010, 0.019, 0.0003),
        ".01 .85 .01" if dest else ".92 .015 .01",
        **VIS,
    )
    if dest:
        x, y, h = task.x + task.gap, task.y + task.gap, task.rim
        for sign in (-1, 1):
            if h:
                box(b, (sign * (x + 0.004), 0, h / 2), (0.004, y + 0.008, h / 2), GOLD)
                box(b, (0, sign * (y + 0.004), h / 2), (x, 0.004, h / 2), GOLD)
            else:
                box(b, (sign * 0.033, 0, 0.0001), (0.002, 0.035, 0.0001), GOLD, **VIS)
                box(b, (0, sign * 0.033, 0.0001), (0.031, 0.002, 0.0001), GOLD, **VIS)


def attach_satellites(root, payload, receiver):
    """Attach two independent 1U assemblies. The top one moves with the grasp adapter."""
    src = ET.parse(ROOT / "models/oresat_1u/satellite.xml")
    for mesh in src.findall("./asset/mesh"):
        mesh.set("file", "oresat_1u/" + mesh.get("file"))
        root.find("asset").append(mesh)
    for parent, prefix, z in [(payload, "A_", 0.05675), (receiver, "B_", -0.06325)]:
        body = ET.parse(ROOT / "models/oresat_1u/satellite.xml").find("./worldbody/body")
        body.remove(body.find("freejoint"))
        body.set("pos", vec((0, 0, z)))
        for node in body.iter():
            if node.get("name"):
                node.set("name", prefix + node.get("name"))
        # In the operator viewer show CAD. In the policy camera use low-cost surfaces.
        for geom in body.iter("geom"):
            if geom.get("group") != "3":
                geom.set("group", "2")
        box(body, (0, 0, 0), (0.054, 0.054, 0.05), BLUE, group="4", **VIS)
        box(body, (0, 0, 0.05055), (0.049, 0.049, 0.0008), ".045 .225 .165", group="4", **VIS)
        for geom in body.findall("geom"):
            if "_rail_" in geom.get("name", ""):
                geom.set("group", "4")
                geom.set("rgba", STEEL + " 1")
        parent.append(body)


def compose(task_name, gravity="earth"):
    task = TASKS[task_name]
    root = ET.parse(ROBOT_XML).getroot()
    root.find("compiler").set("meshdir", str(ROOT / "models"))
    world = root.find("worldbody")
    root.find("option").set("gravity", vec(GRAVITIES[gravity]))
    # Only the terrestrial arm uses gravity compensation. The payload is always free.
    if gravity == "earth":
        for body in world.iter("body"):
            body.set("gravcomp", "1")
    for j, damping in enumerate([260, 330, 220, 95, 90, 85], 1):
        world.find(f".//joint[@name='joint_{j}']").set("damping", str(damping))
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "quality", offsamples="0")
    ET.SubElement(visual, "map", znear=".01", zfar="4")
    ET.SubElement(world, "light", pos=".6 0 1", dir="0 0 -1", castshadow="false")
    ET.SubElement(
        world, "camera", name="overhead", pos=".95 0 .87", xyaxes="0 1 0 -.75 0 .35", fovy="36"
    )
    if gravity == "zero":
        from .sky import add_earth

        add_earth(root)
    else:
        # Top surface at world z=0. The fixed URDF root is bolted to this table.
        box(world, (0.42, 0, -0.03), (0.65, 0.56, 0.03), ".17 .20 .23", name="worktop")
        for x in (-0.14, 0.98):
            for y in (-0.47, 0.47):
                box(world, (x, y, -0.4), (.035, .035, .34), ".28 .32 .37")
        ET.SubElement(world, "geom", type="plane", pos="0 0 -.74", size="2 2 .05",
                      rgba=".10 .125 .145 1")
    # Lightweight camera-only silhouettes for the links. Full STL collision geometry is retained.
    for link, end, radius in [
        ("link_2", ".56 0 0", ".057"),
        ("link_3", "0 -.516 0", ".05"),
        ("link_5", "0 -.124 0", ".045"),
        ("base", "0 0 .064", ".033"),
    ]:
        ET.SubElement(
            world.find(f".//body[@name='{link}']"),
            "geom",
            type="capsule",
            size=radius,
            fromto="0 0 0 " + end,
            group="4",
            rgba=".18 .24 .3 1",
            **VIS,
        )
    for side in ["left", "right"]:
        for pad in [1, 2]:
            world.find(f".//geom[@name='{side}_pad{pad}']").set("group", "4")
        box(
            world.find(f".//body[@name='{side}_pad']"),
            (0, 0, -0.020),
            (0.009, 0.008, 0.02),
            BLUE,
            group="4",
            **VIS,
        )
    platform(world, task, False)
    platform(world, task, True)
    part = ET.SubElement(world, "body", name="payload", pos=".6 -.145 .12")
    ET.SubElement(part, "freejoint", name="payload_free")
    if task_name == "satellite_join":
        attach_satellites(root, part, world.find("./body[@name='B']"))
        # Stiffer high-friction inserts for the 1 kg handling fixture.
        for side in ("left", "right"):
            for index in (1, 2):
                pad = world.find(f".//geom[@name='{side}_pad{index}']")
                pad.set("solref", ".0015 1")
                pad.set("friction", "1.1 .007 .0001")
                pad.set("condim", "4")
    elif task_name == "panel_mount":
        # Preserve the original board mesh and cells. Its local origin is mid-PCB.
        panel = ET.parse(ROOT / "models/oresat_1u/panel.xml").getroot()
        board = panel.find("./asset/mesh[@name='oresat_board']")
        board.set("file", "oresat_1u/" + board.get("file"))
        root.find("asset").append(board)
        for geom in panel.findall(".//body[@name='oresat_panel']/geom"):
            xyz = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
            xyz[2] += task.base / 2
            geom.set("pos", vec(xyz))
            part.append(geom)
    else:
        box(
            part,
            (0, 0, task.base / 2),
            (task.x, task.y, task.base / 2),
            BLUE,
            mass=".13" if task_name == "module_dock" else ".045",
        )
        if task_name == "module_dock":
            for i in (-1, 1):
                for j in (-1, 1):
                    box(part, (0.041 * i, 0.041 * j, 0.038), (0.004, 0.004, 0.038), GOLD, **VIS)
    # An explicit handling adapter avoids grasping the thin PCB by a solar cell.
    box(
        part,
        (0, 0, task.base + 0.025),
        (0.017, 0.016, 0.025),
        ".91 .4 .09",
        name="handle",
        mass=".025",
        friction="1 .005 .0001",
    )
    return root


def build(task_name, gravity="earth"):
    return mj.MjModel.from_xml_string(ET.tostring(compose(task_name, gravity), encoding="unicode"))
