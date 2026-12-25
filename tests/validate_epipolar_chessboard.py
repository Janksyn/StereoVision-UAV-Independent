import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.acquisition import StereoCapture
from stereo.rectification import StereoRectifier

cv2.setNumThreads(2)

rectifier = StereoRectifier(
    ROOT / "calibration/calibracao_stereo_185mm.npz"
)

pattern = (9, 6)

errors_before = []
errors_after = []
disparities = []

accepted = 0

print("Position the chessboard in both cameras.", flush=True)

with StereoCapture() as capture:

    capture.read()

    for attempt in range(60):

        frame = capture.read()

        left_rect, right_rect = rectifier.rectify(
            frame.left, frame.right
        )

        images = (
            frame.left,
            frame.right,
            left_rect,
            right_rect
        )

        corners = []

        for image in images:

            found, points = cv2.findChessboardCornersSB(
                image, pattern
            )

            if not found:
                break

            points = points.reshape(-1, 2)

            # Standardize corner ordering for an
            # approximately horizontal chessboard.
            if points[0, 0] > points[-1, 0]:
                points = points[::-1]

            corners.append(points)

        if len(corners) != 4:

            print(
                f"Attempt {attempt+1}: "
                "chessboard not detected in all images",
                flush=True
            )

            continue

        raw_left, raw_right, rect_left, rect_right = corners

        before = np.abs(
            raw_left[:, 1] - raw_right[:, 1]
        )

        after = np.abs(
            rect_left[:, 1] - rect_right[:, 1]
        )

        disparity = (
            rect_left[:, 0] - rect_right[:, 0]
        )

        errors_before.extend(before)
        errors_after.extend(after)
        disparities.extend(disparity)

        accepted += 1

        print(
            f"Pair {accepted:02d} | "
            f"Before: {np.median(before):.3f} px | "
            f"After: {np.median(after):.3f} px | "
            f"P95: {np.percentile(after,95):.3f} px | "
            f"Disparity: {np.median(disparity):.3f} px",
            flush=True
        )

        if accepted >= 10:
            break

if not accepted:
    raise RuntimeError("No chessboard pairs detected")

before = np.asarray(errors_before)
after = np.asarray(errors_after)
disparities = np.asarray(disparities)

print("\n========== CHESSBOARD VALIDATION ==========")
print("Accepted pairs:", accepted)
print("Evaluated corners:", len(after))

print(
    f"\n{'Metric':<24}"
    f"{'Before':>12}"
    f"{'After':>12}"
)

for name, function in (
    ("Mean (px)", np.mean),
    ("Median (px)", np.median),
    ("RMS (px)", lambda x: np.sqrt(np.mean(x*x))),
    ("P95 (px)", lambda x: np.percentile(x,95)),
    ("Maximum (px)", np.max),
):

    print(
        f"{name:<24}"
        f"{function(before):>12.4f}"
        f"{function(after):>12.4f}"
    )

print("\nResidual vertical error:")

for threshold in (0.5, 1.0, 2.0, 3.0):

    print(
        f"Within {threshold:.1f} px: "
        f"{100*np.mean(after <= threshold):.2f}%"
    )

print(
    f"Positive disparities: "
    f"{100*np.mean(disparities > 0):.2f}%"
)
