"""Draw vector tag36h11 targets on A4 and verify the rasterized page with the detector."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf as pdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assembly.apriltag import FAMILY, SIZE

MM = 72 / 25.4
BLACK = (0.03, 0.09, 0.17)
BLUE = (0.03, 0.34, 0.47)
LABELS = (
    "Table / source A",
    "Table / receiver B",
    "V / red block",
    "V / blue block",
    "V / red socket",
    "V / blue socket",
)


def build(out):
    with pdf.open() as doc:
        page = doc.new_page(width=210 * MM, height=297 * MM)

        def text(x, y, words, size=10, bold=False):
            page.insert_text(
                (x * MM, y * MM),
                words,
                fontsize=size,
                color=BLACK if bold else BLUE,
                fontname="hebo" if bold else "helv",
            )

        text(15, 13, "A0912    /    AprilTag 36h11", 18, True)
        text(
            15,
            20,
            "Print at 100% on A4. Verify the 56 mm outer black edge. Keep the 7 mm white border.",
            10,
        )
        for i, label in enumerate(LABELS):
            x, y = 22 + 96 * (i % 2), 30 + 83 * (i // 2)
            text(x, y - 2, f"ID 0{i}    {label}", 10, True)
            page.draw_rect(
                pdf.Rect(x * MM, y * MM, (x + 70) * MM, (y + 70) * MM),
                color=(0.62, 0.67, 0.73),
                width=0.45,
                dashes="[2 3] 0",
            )
            pattern = cv2.aruco.generateImageMarker(FAMILY, i, 8)
            pitch = SIZE * 1000 / 8
            shape = page.new_shape()
            for r, c in np.argwhere(pattern == 0):
                a, b = x + pitch * (1 + c), y + pitch * (1 + r)
                shape.draw_rect(pdf.Rect(a * MM, b * MM, (a + pitch) * MM, (b + pitch) * MM))
            shape.finish(color=None, fill=(0, 0, 0), width=0)
            shape.commit()
        page.draw_line((22 * MM, 280 * MM), (122 * MM, 280 * MM), color=BLACK, width=0.8)
        for x in range(22, 123, 10):
            page.draw_line((x * MM, 278 * MM), (x * MM, 282 * MM), color=BLACK, width=0.8)
        text(127, 281, "100 mm check line", 10, True)
        text(22, 289, "Cut on the dotted lines. Keep each tag flat and square to its mount.", 9)
        doc.save(out, garbage=4, deflate=True)
    with pdf.open(out) as doc:
        pix = doc[0].get_pixmap(dpi=180, colorspace=pdf.csGRAY)
        raster = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
        corners, ids, _ = cv2.aruco.ArucoDetector(FAMILY).detectMarkers(raster)
        if ids is None or sorted(ids.ravel()) != list(range(6)):
            raise RuntimeError("tag verification failed")
        for quad in corners:
            side_mm = np.linalg.norm(np.diff(quad[0], axis=0), axis=1) * 25.4 / 180
            if np.max(abs(side_mm - 1000 * SIZE)) > 0.4:
                raise RuntimeError("wrong tag dimensions")
    print(out, "6 IDs verified")


if __name__ == "__main__":
    build(ROOT / "results/campaign/apriltag_A4.pdf")
