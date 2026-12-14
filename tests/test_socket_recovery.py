"""The unmarked workpiece must expose its direction by geometry alone."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from assembly import vision_camera as camera
from assembly import vision_rig
from assembly.cube_rebuild import Rejected
from assembly.transfer_cases import CASES, DECK, EDGE
from assembly.vision_recovery import socket_direction

CENTER = np.array([0.6, 0.0, DECK + EDGE / 2])


def test_scoped_socket():
    with vision_rig.using_curves({}):
        cube = vision_rig.make_bench(CASES["08"]).find("worldbody/body[@name='cube_B']")
        assert not cube.findall("geom[@type='cylinder']")
        colors = {g.get("rgba") for g in cube.findall("geom") if g.get("mass") == "0"}
        assert len(colors) == 1
    assert (
        vision_rig.make_bench(CASES["08"]).find(".//geom[@name='north_B']") is not None
    )


@pytest.mark.parametrize(
    "axis", [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), None]
)
def test_depth_of_unmarked_socket(axis):
    from assembly.transfer_rig import rgba

    xml = ET.fromstring(
        '<mujoco><worldbody><body pos=".6 0 .126"><geom name="solid_B" type="box" size=".04 .04 .04"/></body></worldbody></mujoco>'
    )
    body = xml.find("worldbody/body")
    body.find("geom").set("rgba", rgba("B"))
    if axis is not None:
        vision_rig.socket_surface(body)
        body.set("zaxis", " ".join(map(str, axis)))
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    frames = tuple(camera._buffers.renderer(model).frames(model, data))
    if axis is None:
        with pytest.raises(Rejected):
            socket_direction(frames)
    else:
        assert np.allclose(camera.estimate(frames)["B"], CENTER, atol=0.002)
        assert np.array_equal(socket_direction(frames), axis)
