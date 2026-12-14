"""Colour and support graphs transcribed from paper/task, in cube-edge units.

On the default camera, column increases to the right, row towards the viewer.
A string at one cell lists the stack bottom first. This is a reconstruction,
not the metric poses or the time base of the originating simulator.
"""

from dataclasses import dataclass

import numpy as np

EDGE = 0.080
DECK = 0.086
TAGS = "RBGOVYMSCTLADIEJ"
PALETTE = dict(
    zip(
        TAGS,
        (
            "dc3545",
            "447cef",
            "24bd5f",
            "f39024",
            "af4fee",
            "f1ed32",
            "f148a1",
            "b1bac4",
            "16d9f2",
            "118d92",
            "fe958f",
            "f7be25",
            "6584b3",
            "6749d8",
            "c66539",
            "9bd733",
        ),
        strict=True,
    )
)


@dataclass(frozen=True)
class Case:
    code: str
    title: str
    start: dict
    goal: dict
    category: str = "layout"
    scored: bool = True


def piles(*items):
    xyz = {}
    for col, row, names in items:
        for z, key in enumerate(names):
            if key not in PALETTE or key in xyz:
                raise ValueError(f"duplicate/unknown {key}")
            xyz[key] = (col, row, z)
    return xyz


def grid(rows, dx=1.75, dy=1.38):
    words = rows.split()
    n = len(words[0])
    if any(len(r) != n for r in words):
        raise ValueError(rows)
    return piles(
        *(
            ((j - (n - 1) / 2) * dx, (i - (len(words) - 1) / 2) * dy, k)
            for i, r in enumerate(words)
            for j, k in enumerate(r)
            if k != "."
        )
    )


def state(text):
    return np.array([int(c == "B") for c in text if c in "RB"], dtype=np.uint8)


def board(code, title, start, goal=None):
    return Case(
        code,
        title,
        {"bits": state(start).tolist()},
        {"bits": state(goal or "R" * 24).tolist()},
        "buttons",
        goal is not None,
    )


def collection():
    yield Case(
        "01", "4개 교차 재배치", grid("GR BO", 3.0, 2.6), grid("RO GB", 3.0, 2.6)
    )
    yield Case(
        "02",
        "4단 탑",
        piles((-3, -1.1, "O"), (-0.65, -1.1, "G"), (-3, 1.1, "B"), (-0.65, 1.1, "R")),
        piles((2.3, 0, "RBOG")),
        "stack",
    )
    yield Case(
        "03",
        "밀집된 2단 더미 분리",
        piles(
            (-0.555, -0.555, "SR"),
            (0.555, -0.555, "OY"),
            (-0.555, 0.555, "BV"),
            (0.555, 0.555, "MG"),
        ),
        piles(
            (-2.7, 0, "YO"),
            (2.7, 0, "VB"),
            (-0.9, -1.15, "M"),
            (0.9, -1.15, "G"),
            (-0.9, 1.15, "R"),
            (0.9, 1.15, "S"),
        ),
        "stack",
    )
    yield Case(
        "04",
        "2단 탑 네 쌍",
        piles(
            (-2.9, -1.25, "GY"),
            (2.9, -1.25, "RO"),
            (-2.9, 1.25, "VB"),
            (2.9, 1.25, "SM"),
        ),
        piles((-3, 0, "OR"), (3, 0, "BV"), (0, -1.55, "MS"), (0, 1.55, "YG")),
        "stack",
    )
    yield board("06", "4×6 퍼즐 · 24회", "R" * 24, "BRRRRB RBBBBR RBBBBR BRRRRB")
    yield Case(
        "07",
        "10개 열 재배치",
        grid("TCSM Y..O G..R B..V", 1.85, 1.28),
        grid("T.C. .SM. .YO. GRBV", 1.85, 1.28),
    )
    yield Case(
        "08",
        "외력 후 재배치",
        grid("B.V. GSYR .M.O", 1.85, 1.62),
        grid(".O.M GSYR V.B.", 1.85, 1.62),
        "recovery",
    )
    smile = piles(
        (-1.55, -2.1, "R"),
        (-1.55, -0.85, "B"),
        (1.55, -2.1, "O"),
        (1.55, -0.85, "G"),
        (-3.92, 0.15, "V"),
        (-2.8, 1.10, "Y"),
        (-1.68, 1.75, "M"),
        (-0.56, 2.08, "S"),
        (0.56, 2.08, "C"),
        (1.68, 1.75, "T"),
        (2.8, 1.10, "L"),
        (3.92, 0.15, "A"),
    )
    yield Case(
        "12",
        "12개 웃는 얼굴",
        piles(
            (-3.5, -1.15, "B"),
            (-2.32, -1.7, "T"),
            (-1.14, -1.4, "L"),
            (0.88, -0.8, "V"),
            (2.04, -0.67, "M"),
            (3.23, -1.67, "A"),
            (-3.22, 0.15, "C"),
            (-1.84, 0.22, "G"),
            (3.68, 0.26, "R"),
            (-2.47, 1.56, "S"),
            (0.08, 1.79, "O"),
            (2.26, 1.7, "Y"),
        ),
        smile,
    )
    yield Case(
        "14",
        "12개 격자 재배치",
        grid("YMLV RSBA TOCG", 1.92),
        grid("GCLV RSBA TOMY", 1.92),
    )
    yield Case(
        "15",
        "16개 격자 재배치",
        grid("TOJC BMSE VDLI YGAR"),
        grid("RAJC BMSE VDLI YGOT"),
    )
    yield Case(
        "16",
        "3단 쌍둥이 탑",
        piles(
            (-2.85, -0.6, "Y"),
            (-1.6, -0.28, "G"),
            (-0.92, -1.55, "V"),
            (-0.1, -0.06, "M"),
            (1.12, -1.28, "B"),
            (2.8, 0.08, "R"),
            (-1.02, 1.4, "S"),
            (2.59, 1.8, "O"),
        ),
        piles((-3, 0, "M"), (-1, 0, "RBO"), (1, 0, "GVY"), (3, 0, "S")),
        "stack",
    )
    yield Case(
        "17",
        "3·2·2·1 계단",
        piles(
            (-2.7, -1.91, "V"),
            (-2.32, -0.73, "Y"),
            (-2.99, 0.67, "G"),
            (-1.87, 1.98, "O"),
            (-0.32, 1.74, "S"),
            (1.31, -0.33, "B"),
            (2.76, -0.91, "R"),
            (2.9, 1.83, "M"),
        ),
        piles((-3, 0, "RBO"), (-1, 0, "GV"), (1, 0, "YM"), (3, 0, "S")),
        "stack",
    )
    yield Case(
        "18", "8개 · 3열 패턴", grid("SVMB ROYG", 1.78), grid("ROY B.G MVS", 2.6, 1.75)
    )
    yield Case(
        "19",
        "8개 · 엇갈림",
        piles(
            (-2.7, -1.56, "G"),
            (-1, 0.02, "V"),
            (0.66, -1.4, "R"),
            (2.62, -0.06, "O"),
            (-2.63, 1, "S"),
            (-1.05, 2.18, "M"),
            (0.86, 1, "Y"),
            (2.8, 2.2, "B"),
        ),
        piles(
            (-2.8, -0.22, "M"),
            (-0.94, -1.55, "S"),
            (0.94, -0.21, "V"),
            (2.8, -1.5, "G"),
            (-2.8, 1.76, "B"),
            (-0.94, 0.48, "Y"),
            (0.94, 1.76, "O"),
            (2.8, 0.53, "R"),
        ),
    )
    scramble = piles(
        (-3.77, 0.05, "E"),
        (-2.63, 0.28, "S"),
        (-2.18, -1.49, "J"),
        (-1, -0.91, "Y"),
        (0.1, -2.2, "B"),
        (1.27, -2.02, "R"),
        (0.76, -0.71, "V"),
        (-0.21, 0.5, "A"),
        (2.06, 0.19, "D"),
        (2.8, -1.02, "C"),
        (3.93, -1.61, "L"),
        (-3.15, 1.91, "G"),
        (-1.83, 1.5, "M"),
        (0.25, 2.03, "T"),
        (1.77, 1.65, "I"),
        (3.78, 0.48, "O"),
    )
    yield Case("20", "16개 무작위 배치", scramble, grid("GCDS OIAJ MLRT BVEY"))
    yield Case(
        "24",
        "16개 전 위치 교환",
        grid("MSVJ AGRT LEDI BOYC"),
        grid("ILED CBOY JMSV TAGR"),
    )
    pyramid = piles(
        (-3, 0, "M"), (-1.035, 0, "R"), (0, 0, "B"), (1.035, 0, "O"), (3, 0, "S")
    )
    pyramid.update(V=(0.5175, 0, 1), G=(-0.5175, 0, 1), Y=(0, 0, 2))
    yield Case(
        "27",
        "벽돌 피라미드 3·2·1",
        piles(
            (-2.8, -1, "O"),
            (-3.35, 1.26, "B"),
            (-1.99, 0.5, "G"),
            (-0.26, -1.86, "Y"),
            (1.55, -0.93, "R"),
            (2.73, -1.9, "M"),
            (1.88, 1.53, "S"),
            (3.43, 1.29, "V"),
        ),
        pyramid,
        "stack",
    )
    yield Case(
        "32",
        "4개 · 좌우 간격",
        grid("RG OB", 3, 2.2),
        piles(
            (-2.65, -1.1, "R"), (0.65, -1.1, "G"), (-0.65, 1.1, "O"), (2.65, 1.1, "B")
        ),
    )
    yield Case(
        "33", "4개 · 안쪽으로", grid("GO RB", 5.9, 2.7), grid("RG BO", 1.95, 1.34)
    )
    yield Case(
        "34",
        "4개 · 쌓인 큐브 분리",
        piles((-0.6, 0, "GO"), (0.6, 0, "BR")),
        grid("OB GR", 5.6, 2.75),
        "stack",
    )
    yield Case(
        "35",
        "8개 · 빈칸 패턴",
        grid("G.O. SMRV .Y.B", 1.85, 1.67),
        grid(".B.Y SMRV O.G.", 1.85, 1.67),
    )
    yield board("36", "4×6 퍼즐 · 혼합색", "BBRBBB RRBRBR RBRBRR BBBRBB", "R" * 24)
    yield board("37", "4×6 퍼즐 · 전체 반전", "B" * 24, "R" * 24)
    yield board("38", "4×6 퍼즐 · 대각선", "R" * 24, "BBBBBR BBRBRB BRBRBB RBBBBB")
    yield board("41", "자유 누르기", "RRRBRR BBBBRB BBBBRR BBBRBB")
    yield Case(
        "W0",
        "경로 후보 비교",
        piles((-3, -1.55, "MB"), (3, -1.55, "GY"), (-3, 1.55, "OR"), (3, 1.55, "SV")),
        piles((-3, 0, "YG"), (3, 0, "RO"), (0, -1.55, "VS"), (0, 1.55, "BM")),
        "paths",
        False,
    )


CASES = {item.code: item for item in collection()}


def world(slot):
    x, y, z = slot
    return np.array([0.60 + EDGE * y, EDGE * x, DECK + EDGE * (z + 0.5)])


def neighbors(key):
    r, c = divmod(key, 6)
    return [k for k in range(24) if abs(k // 6 - r) + abs(k % 6 - c) <= 1]


def solve_puzzle(initial, target):
    """Eliminate the cross-neighbour toggle equations over GF(2)."""
    a = np.zeros((24, 25), dtype=np.uint8)
    for j in range(24):
        a[neighbors(j), j] = 1
    a[:, 24] = np.bitwise_xor(initial, target)
    for i in range(24):
        pivot = i + int(np.flatnonzero(a[i:, i])[0])
        a[[pivot, i]] = a[[i, pivot]]
        for k in range(24):
            if i != k and a[k, i]:
                a[k] ^= a[i]
    return np.flatnonzero(a[:, -1]).tolist()
