"""The README must embed the measured samples from this Multiple Loops release, even offline."""

import base64
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/diagrams"


def test_training_samples_match_release():
    samples = json.loads((DOCS / "samples/evidence.json").read_bytes())
    files = json.loads((ROOT / "release/multiple-loops.json").read_bytes())["files"]
    digests = {f["path"]: f["sha256"] for f in files}
    assert samples["model"] == digests["runs/autonomy/unified.npz"]
    for key, source in (("table", "lerobot"), ("pair", "lerobot_pair")):
        report = json.loads((ROOT / f"results/campaign/{source}.json").read_bytes())
        ep = samples["observations"][key]
        assert ep["fps"] == report["fps"]
        assert 0 <= ep["episode"] < report["episodes"] == samples["demonstrations"][key]
        angles = ep["joint_1_rad"]
        assert len(angles) * report["episodes"] == report["frames_verified"]
        assert all(math.isfinite(a) for a in angles)
        assert ep["frames"] == sorted(set(ep["frames"]))
        for i in ep["frames"]:
            assert 0 <= i < len(angles)
            assert f"{key}-{i}.png" in samples["images"]
        for i in samples["runs"][key]["frames"]:
            assert 0 <= i < samples["runs"][key]["ticks"]
            assert f"run-{key}-{i}.png" in samples["images"]


@pytest.mark.parametrize("lang,readme", [("ko", "README.md"), ("en", "README.en.md")])
def test_bilingual_figures_are_self_contained(lang, readme):
    samples = json.loads((DOCS / "samples/evidence.json").read_bytes())
    for name, digest in samples["images"].items():
        assert (
            hashlib.sha256((DOCS / "samples" / name).read_bytes()).hexdigest() == digest
        )
    body = (ROOT / readme).read_text(encoding="utf-8")
    names = ("architecture", "feedback-loops", "single-arm-experiments", "pipeline")
    positions = [body.index(f'src="docs/diagrams/{lang}/{name}.png"') for name in names]
    assert positions == sorted(positions)
    for name in names:
        base = DOCS / lang
        for suffix, attribute in ((".png", "src"), ("-mobile.png", "srcset")):
            png = base / (name + suffix)
            assert f'{attribute}="{png.relative_to(ROOT).as_posix()}"' in body
            with Image.open(png) as image:
                assert (image.height > image.width) == (suffix == "-mobile.png")
                image.verify()
        svg = ET.parse(base / (name + ".svg")).getroot()
        assert svg.get("lang") == lang and svg.findtext("{*}desc")
        if name in ("feedback-loops", "single-arm-experiments"):
            assert f"(docs/diagrams/{lang}/{name}.svg)" in body
            assert not svg.findall(".//{*}image")  # Pure vector schematics
            continue
        embedded = set()
        for element in svg.findall(".//{*}image"):
            prefix, data = element.attrib["href"].split(",", 1)
            assert prefix in {"data:image/png;base64", "data:image/jpeg;base64"}
            embedded.add(
                hashlib.sha256(base64.b64decode(data, validate=True)).hexdigest()
            )
        expected = {
            digest
            for file, digest in samples["images"].items()
            if file.startswith("run-") == (name == "architecture")
        }
        if name == "architecture":
            for code in ("27", "38"):
                trial = json.loads(
                    (ROOT / "docs/tasks" / code / "trial.json").read_bytes()
                )
                expected.add(trial["sha256"]["end.jpg"])
        assert embedded == expected
