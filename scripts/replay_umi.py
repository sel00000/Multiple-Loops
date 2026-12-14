"""Build a synthetic tracking stream from one recorded vertical-grasp expert demo."""

import argparse
import json
from pathlib import Path

import numpy as np


def pose(xyz, grip):
    return {
        "enable": True,
        "tracked": True,
        "position_m": xyz.tolist(),
        "quaternion_xyzw": [0, 0, 0, 1],
        "width_m": float(0.085 * (1 - grip)),
        "replay": True,
    }


parser = argparse.ArgumentParser()
parser.add_argument("episode", type=Path)
parser.add_argument("--out", type=Path, default=Path("runs/umi_replay.jsonl"))
args = parser.parse_args()
with np.load(args.episode / "frames.npz", allow_pickle=False) as data:
    home = data["tcp"][0]
    packets = [{"enable": False}, pose(np.zeros(3), 0)]
    packets.extend(pose(p - home, g) for p, g in zip(data["target_tcp"], data["action"][:, -1]))
    packets.extend([{"enable": False}, {"event": "stop"}])
args.out.parent.mkdir(exist_ok=True, parents=True)
args.out.write_text("".join(json.dumps(packet) + "\n" for packet in packets))
