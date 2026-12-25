import sys
from pathlib import Path
from time import perf_counter, process_time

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

floating = StereoRectifier(
    calibration, fixed_point=False
)

fixed = StereoRectifier(
    calibration, fixed_point=True
)

print("Capturing real stereo images...", flush=True)

samples = []

with StereoCapture() as capture:

    capture.read()

    for _ in range(20):

        frame = capture.read()

        samples.append(
            (frame.left, frame.right)
        )

print("Captured pairs:", len(samples))

rng = np.random.default_rng(42)

estimators = {
    "FLOAT": floating,
    "FIXED": fixed
}

results = {
    name: {"wall": [], "cpu": []}
    for name in estimators
}

for estimator in estimators.values():

    for left, right in samples:
        estimator.rectify(left, right)

for _ in range(20):

    for left, right in samples:

        for name in rng.permutation(
            list(estimators)
        ):

            estimator = estimators[name]

            cpu_start = process_time()
            wall_start = perf_counter()

            estimator.rectify(left, right)

            results[name]["wall"].append(
                (perf_counter() - wall_start) * 1000
            )

            results[name]["cpu"].append(
                (process_time() - cpu_start) * 1000
            )

print("\n========== RECTIFICATION BENCHMARK ==========")

for name, data in results.items():

    memory = sum(
        array.nbytes
        for maps in estimators[name].maps
        for array in maps
    )

    print(f"\n{name}")
    print(f"Measurements: {len(data['wall'])}")
    print(f"Mean wall: {np.mean(data['wall']):.4f} ms")
    print(f"P95 wall: {np.percentile(data['wall'],95):.4f} ms")
    print(f"Mean CPU: {np.mean(data['cpu']):.4f} ms")
    print(f"Map memory: {memory/1024**2:.4f} MiB")

absolute_sum = 0
different = 0
maximum = 0
total = 0

for left, right in samples:

    output_float = floating.rectify(left, right)
    output_fixed = fixed.rectify(left, right)

    for first, second in zip(
        output_float, output_fixed
    ):

        difference = np.abs(
            first.astype(np.int16)
            - second.astype(np.int16)
        )

        absolute_sum += difference.sum()
        different += np.count_nonzero(difference)
        maximum = max(maximum, int(difference.max()))
        total += difference.size

print("\n========== NUMERICAL COMPARISON ==========")

print(f"Compared pixels: {total}")
print(f"MAE: {absolute_sum/total:.8f}")
print(f"Maximum difference: {maximum}")
print(f"Different pixels: {100*different/total:.6f}%")

cpu_reduction = 100 * (
    1 - np.mean(results["FIXED"]["cpu"])
    / np.mean(results["FLOAT"]["cpu"])
)

print(f"CPU reduction: {cpu_reduction:+.2f}%")
