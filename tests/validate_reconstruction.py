import sys
from pathlib import Path
from time import perf_counter, process_time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.reconstruction import MetricReconstructor

cv2.setNumThreads(2)

with np.load(
    ROOT / "calibration/calibracao_stereo_185mm.npz",
    allow_pickle=False
) as calibration:

    Q = calibration["Q"].copy()
    focal = float(calibration["P1"][0, 0])
    baseline = float(calibration["baseline"])

full = MetricReconstructor(Q)
cropped = MetricReconstructor(Q, origin=(160, 100))

print("========== METRIC RECONSTRUCTION ==========")

print(f"Focal length: {focal:.6f} px")
print(f"Baseline: {baseline:.9f} m")

print(
    f"\n{'Disparity':>10}"
    f"{'Expected(m)':>15}"
    f"{'Measured(m)':>15}"
    f"{'Error(mm)':>15}"
)

errors = []

for disparity in (8, 16, 32, 64, 96, 120):

    image = np.full(
        (200, 320),
        disparity * 16,
        dtype=np.int16
    )

    points = cropped.reconstruct(image)

    expected = focal * baseline / disparity

    measured = float(
        np.median(points[:, :, 2])
    )

    error = abs(measured - expected) * 1000

    errors.append(error)

    print(
        f"{disparity:>10}"
        f"{expected:>15.6f}"
        f"{measured:>15.6f}"
        f"{error:>15.6f}"
    )

print("\n========== CROP CONSISTENCY ==========")

image = np.full(
    (400, 640),
    40 * 16,
    dtype=np.int16
)

full_points = full.reconstruct(image)

crop_points = cropped.reconstruct(
    image[100:300, 160:480]
)

difference = np.abs(
    full_points[100:300, 160:480]
    - crop_points
)

crop_error = float(difference.max()) * 1000

print(f"Maximum XYZ difference: {crop_error:.6f} mm")

print("\n========== INVALID DISPARITIES ==========")

invalid = np.array(
    [[-16, 0, 640]],
    dtype=np.int16
)

points = cropped.reconstruct(invalid)

assert np.isnan(points[0, :2]).all()
assert np.isfinite(points[0, 2]).all()

print("Negative disparity: rejected")
print("Zero disparity: rejected")
print("Positive disparity: accepted")

print("\n========== PERFORMANCE ==========")

sample = np.full(
    (200, 320),
    40 * 16,
    dtype=np.int16
)

for _ in range(20):
    cropped.reconstruct(sample)

wall = []
cpu = []

for _ in range(300):

    cpu_start = process_time()
    wall_start = perf_counter()

    cropped.reconstruct(sample)

    wall.append(
        (perf_counter() - wall_start) * 1000
    )

    cpu.append(
        (process_time() - cpu_start) * 1000
    )

print(f"Mean wall: {np.mean(wall):.4f} ms")
print(f"P95 wall: {np.percentile(wall,95):.4f} ms")
print(f"Mean CPU: {np.mean(cpu):.4f} ms")

assert max(errors) < 0.01
assert crop_error < 0.01

print("\nVALIDATION PASSED")
