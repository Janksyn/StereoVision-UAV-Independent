import sys
from pathlib import Path
from time import perf_counter, process_time

import cv2
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from stereo.matching import (
    StereoEstimator,
    MatchingSettings
)

cv2.setNumThreads(2)

old_settings = MatchingSettings(
    disparity_count=128,
    window_size=1,
    uniqueness=15,
    speckle_area=150,
    speckle_tolerance=5,
    consistency_limit=5,
    derivative_limit=63,
    regularization=80000.0,
    edge_sensitivity=1.8
)

old_estimator = StereoEstimator(old_settings)

# Preserve the previous P1 and P2 values.
old_estimator.primary.setP1(24)
old_estimator.primary.setP2(96)
old_estimator.secondary = cv2.ximgproc.createRightMatcher(
    old_estimator.primary
)

new_estimator = StereoEstimator()

rng = np.random.default_rng(42)
samples = []

for shift in (20, 40, 60, 80, 100):

    reference = rng.integers(
        0, 256, (200, 320), dtype=np.uint8
    )

    companion = np.zeros_like(reference)

    companion[:, :-shift] = reference[:, shift:]

    samples.append((reference, companion, shift))


def benchmark(estimator):

    wall_times = []
    cpu_times = []
    confidence = []
    errors = []

    for _ in range(10):
        for left, right, expected in samples:
            estimator.estimate(left, right)

    for _ in range(30):
        for left, right, expected in samples:

            cpu_start = process_time()
            wall_start = perf_counter()

            result = estimator.estimate(left, right)

            wall_times.append(
                (perf_counter() - wall_start) * 1000
            )

            cpu_times.append(
                (process_time() - cpu_start) * 1000
            )

            disparity = (
                result.left.astype(np.float32) / 16
            )

            valid = (
                (disparity > 0)
                & (result.confidence >= 128)
            )

            confidence.append(100 * np.mean(valid))

            if np.any(valid):
                errors.append(
                    abs(np.median(disparity[valid]) - expected)
                )

    return {
        "wall_mean": np.mean(wall_times),
        "wall_p95": np.percentile(wall_times, 95),
        "cpu_mean": np.mean(cpu_times),
        "confidence": np.mean(confidence),
        "error": np.mean(errors) if errors else np.nan
    }


previous = benchmark(old_estimator)
independent = benchmark(new_estimator)

print("\n========== BENCHMARK ==========\n")

print(f"{'Metric':<24}{'Previous':>12}{'New':>12}")

for label, key in (
    ("Wall mean (ms)", "wall_mean"),
    ("Wall P95 (ms)", "wall_p95"),
    ("CPU mean (ms)", "cpu_mean"),
    ("Reliable pixels (%)", "confidence"),
    ("Median error (px)", "error"),
):
    print(
        f"{label:<24}"
        f"{previous[key]:>12.3f}"
        f"{independent[key]:>12.3f}"
    )

cpu_change = 100 * (
    independent["cpu_mean"] /
    previous["cpu_mean"] - 1
)

print(f"\nCPU variation: {cpu_change:+.2f}%")
