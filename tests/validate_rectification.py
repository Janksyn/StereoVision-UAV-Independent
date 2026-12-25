import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.acquisition import StereoCapture
from stereo.rectification import StereoRectifier

cv2.setNumThreads(2)

calibration = (
    ROOT / "calibration/calibracao_stereo_185mm.npz"
)

rectifier = StereoRectifier(calibration)

with np.load(calibration, allow_pickle=False) as data:

    geometry = {
        key: data[key].copy()
        for key in (
            "K1", "D1", "K2", "D2",
            "R1", "R2", "P1", "P2"
        )
    }

sift = cv2.SIFT_create(nfeatures=1500)

matcher = cv2.BFMatcher(cv2.NORM_L2)


def mutual_matches(first, second):

    forward = matcher.knnMatch(first, second, k=2)
    backward = matcher.knnMatch(second, first, k=2)

    reverse = {
        pair[0].queryIdx: pair[0].trainIdx
        for pair in backward
        if len(pair) == 2
        and pair[0].distance < 0.75 * pair[1].distance
    }

    return [
        pair[0]
        for pair in forward
        if len(pair) == 2
        and pair[0].distance < 0.75 * pair[1].distance
        and reverse.get(pair[0].trainIdx)
        == pair[0].queryIdx
    ]


before = []
after = []
disparities = []
counts = []

print("Capturing stereo pairs...", flush=True)

with StereoCapture() as capture:

    capture.read()

    for index in range(20):

        frame = capture.read()

        key_left, desc_left = sift.detectAndCompute(
            frame.left, None
        )

        key_right, desc_right = sift.detectAndCompute(
            frame.right, None
        )

        if desc_left is None or desc_right is None:
            print(f"Pair {index+1}: no descriptors")
            continue

        matches = mutual_matches(
            desc_left, desc_right
        )

        if not matches:
            print(f"Pair {index+1}: no matches")
            continue

        points_left = np.float32([
            key_left[m.queryIdx].pt
            for m in matches
        ]).reshape(-1, 1, 2)

        points_right = np.float32([
            key_right[m.trainIdx].pt
            for m in matches
        ]).reshape(-1, 1, 2)

        corrected_left = cv2.undistortPoints(
            points_left,
            geometry["K1"],
            geometry["D1"],
            R=geometry["R1"],
            P=geometry["P1"]
        ).reshape(-1, 2)

        corrected_right = cv2.undistortPoints(
            points_right,
            geometry["K2"],
            geometry["D2"],
            R=geometry["R2"],
            P=geometry["P2"]
        ).reshape(-1, 2)

        raw_left = points_left.reshape(-1, 2)
        raw_right = points_right.reshape(-1, 2)

        original_error = np.abs(
            raw_left[:, 1] - raw_right[:, 1]
        )

        corrected_error = np.abs(
            corrected_left[:, 1]
            - corrected_right[:, 1]
        )

        disparity = (
            corrected_left[:, 0]
            - corrected_right[:, 0]
        )

        before.extend(original_error)
        after.extend(corrected_error)
        disparities.extend(disparity)
        counts.append(len(matches))

        print(
            f"Pair {index+1:02d} | "
            f"Matches: {len(matches):3d} | "
            f"Before: {np.median(original_error):.3f} px | "
            f"After: {np.median(corrected_error):.3f} px",
            flush=True
        )

if not after:
    raise RuntimeError("No valid correspondences")

before = np.asarray(before)
after = np.asarray(after)
disparities = np.asarray(disparities)

print("\n========== EPIPOLAR VALIDATION ==========")

print(f"Evaluated pairs: {len(counts)}")
print(f"Total correspondences: {len(after)}")

print(
    f"\n{'Metric':<24}"
    f"{'Before':>12}"
    f"{'After':>12}"
)

for name, function in (
    ("Mean (px)", np.mean),
    ("Median (px)", np.median),
    ("RMS (px)", lambda x: np.sqrt(np.mean(x*x))),
    ("P95 (px)", lambda x: np.percentile(x, 95)),
    ("Maximum (px)", np.max),
):
    print(
        f"{name:<24}"
        f"{function(before):>12.4f}"
        f"{function(after):>12.4f}"
    )

print("\nResidual vertical error:")

for threshold in (0.5, 1.0, 2.0, 3.0):

    percentage = 100 * np.mean(
        after <= threshold
    )

    print(
        f"Within {threshold:.1f} px: "
        f"{percentage:.2f}%"
    )

print(
    f"\nPositive disparities: "
    f"{100*np.mean(disparities > 0):.2f}%"
)

print(
    f"Median disparity: "
    f"{np.median(disparities):.3f} px"
)
