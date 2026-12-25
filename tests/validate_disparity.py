import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from stereo.matching import StereoEstimator

cv2.setNumThreads(2)

estimator = StereoEstimator()
rng = np.random.default_rng(42)

print("OpenCV:", cv2.__version__)
print("Settings:", estimator.settings)
print()

print(
    f"{'Shift':>6}"
    f"{'Map':>10}"
    f"{'Coverage':>10}"
    f"{'Bias':>10}"
    f"{'MAE':>10}"
    f"{'RMSE':>10}"
    f"{'P95':>10}"
    f"{'Bad-1 %':>10}"
)

for shift in (20, 40, 60, 80, 100):

    left = rng.integers(
        0, 256, (200, 320), dtype=np.uint8
    )

    right = np.zeros_like(left)
    right[:, :-shift] = left[:, shift:]

    result = estimator.estimate(left, right)

    raw = result.left.astype(np.float32) / 16.0
    refined = result.refined.astype(np.float32) / 16.0

    valid = (
        (result.confidence >= 128)
        & (raw > 0)
        & (refined > 0)
    )

    coverage = 100 * np.mean(valid)

    if not np.any(valid):
        print(f"{shift}: No valid pixels")
        continue

    for name, disparity in (
        ("RAW", raw),
        ("WLS", refined),
    ):

        error = disparity[valid] - shift
        absolute = np.abs(error)

        bias = np.mean(error)
        mae = np.mean(absolute)
        rmse = np.sqrt(np.mean(error**2))
        p95 = np.percentile(absolute, 95)
        bad1 = 100 * np.mean(absolute > 1.0)

        print(
            f"{shift:>6}"
            f"{name:>10}"
            f"{coverage:>10.3f}"
            f"{bias:>10.4f}"
            f"{mae:>10.4f}"
            f"{rmse:>10.4f}"
            f"{p95:>10.4f}"
            f"{bad1:>10.4f}"
        )
