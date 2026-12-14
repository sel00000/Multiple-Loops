"""An inertial visual reference shared by every zero-gravity task and its RGB-D camera."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

TEXTURE = Path(__file__).resolve().parents[1] / "models/orbit/globe_east.png"


def add_earth(root):
    # Project a distant, illuminated Earth into the upper right of the fixed camera.
    # The backdrop has no inertia, collision or effect on the dynamics.
    assets, world = root.find("asset"), root.find("worldbody")
    ET.SubElement(assets, "texture", name="blue_marble", type="2d", file=str(TEXTURE))
    ET.SubElement(
        assets,
        "material",
        name="daylight",
        texture="blue_marble",
        emission="1",
        specular="0",
        shininess="0",
        reflectance="0",
    )
    up = np.array([-0.75, 0, 0.35]) / np.hypot(0.75, 0.35)
    right = np.array([0.0, 1.0, 0.0])
    pos = np.array([0.95, 0, 0.87]) + 3 * (0.292 * right + 0.213 * up - np.cross(right, up))
    ET.SubElement(
        world,
        "geom",
        name="earth_reference",
        type="box",
        material="daylight",
        pos=" ".join(map(str, pos)),
        size=".286 .286 .0001",
        xyaxes="0 1 0 -.75 0 .35",
        contype="0",
        conaffinity="0",
        mass="0",
        group="0",
    )
