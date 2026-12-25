import sys
from pathlib import Path
from time import perf_counter, process_time

import cv2
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from stereo.matching import StereoEstimator, MatchingSettings

cv2.setNumThreads(2)

rng = np.random.default_rng(42)
samples = []

for shift in (20, 40, 60, 80, 100):
    left = rng.integers(
        0, 256, (200, 320), dtype=np.uint8
    )

    right = np.zeros_like(left)
    right[:, :-shift] = left[:, shift:]

    samples.append((left, right, shift))

blocks = (1, 3, 5, 7, 9)

estimators = {
    block: StereoEstimator(
        MatchingSettings(window_size=block)
    )
    for block in blocks
}

results = {
    block: {
        "wall": [],
        "cpu": [],
        "valid": [],
        "error": []
    }
    for block in blocks
}

# Warm-up
for estimator in estimators.values():
    for _ in range(5):
        for left, right, expected in samples:
            estimator.estimate(left, right)

# Alternate configurations to reduce temporal bias.
for iteration in range(30):

    order = rng.permutation(blocks)

    for block in order:

        estimator = estimators[block]
        data = results[block]

        for left, right, expected in samples:

            cpu_start = process_time()
            wall_start = perf_counter()

            result = estimator.estimate(left, right)

            data["wall"].append(
                (perf_counter() - wall_start) * 1000
            )

            data["cpu"].append(
                (process_time() - cpu_start) * 1000
            )

            disparity = (
                result.left.astype(np.float32) / 16.0
            )

            valid = (
                (disparity > 0)
                & (result.confidence >= 128)
            )

            data["valid"].append(
                100 * np.mean(valid)
            )

            if np.any(valid):
                data["error"].append(
                    abs(
                        np.median(disparity[valid])
                        - expected
                    )
                )

print("\n========== BLOCK SIZE BENCHMARK ==========\n")

print(
    f"{'Block':>6}"
    f"{'P1':>7}"
    f"{'P2':>7}"
    f"{'Mean ms':>12}"
    f"{'P95 ms':>12}"
    f"{'CPU ms':>12}"
    f"{'Valid %':>12}"
    f"{'Error px':>12}"
)

for block in blocks:

    data = results[block]

    error = (
        np.mean(data["error"])
        if data["error"] else np.nan
    )

    print(
        f"{block:>6}"
        f"{8*block**2:>7}"
        f"{32*block**2:>7}"
        f"{np.mean(data['wall']):>12.3f}"
        f"{np.percentile(data['wall'],95):>12.3f}"
        f"{np.mean(data['cpu']):>12.3f}"
        f"{np.mean(data['valid']):>12.3f}"
        f"{error:>12.3f}"
    )
