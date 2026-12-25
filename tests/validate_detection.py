import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detection.obstacles import ObstacleDetector

cv2.setNumThreads(2)

calibration = np.load(
    ROOT / "calibration/stereo_20261223-204406.npz"
)

detector = ObstacleDetector(
    calibration["P1"],
    origin=(160, 100)
)

depth = np.full(
    (200, 320),
    np.nan,
    dtype=np.float32
)

confidence = np.zeros(
    depth.shape,
    dtype=np.float32
)

# Two spatially adjacent surfaces at different depths.

depth[50:150, 140:200] = 1.0
depth[50:150, 200:260] = 2.0

confidence[50:150, 140:260] = 255

result = detector.detect(depth, confidence)

assert len(result.obstacles) == 2
assert np.isclose(result.obstacles[0].distance, 1.0)
assert np.isclose(result.obstacles[1].distance, 2.0)

assert np.count_nonzero(result.valid) == 12000
assert np.count_nonzero(result.unknown) == 52000

print("Adjacent obstacle separation: PASS")
print("Unknown region identification: PASS")

for obstacle in result.obstacles:

    print(
        f"Obstacle {obstacle.identifier} | "
        f"Distance={obstacle.distance:.3f} m | "
        f"Area={obstacle.area} px | "
        f"Width={obstacle.width:.3f} m | "
        f"Height={obstacle.height:.3f} m"
    )

# Verify continuous depth variation.

depth[50:150, 140:260] = np.linspace(
    1.0, 1.4, 120
)[None, :]

result = detector.detect(depth, confidence)

assert len(result.obstacles) == 1

print("Continuous sloped surface: PASS")

# Restore two obstacles for timing.

depth[50:150, 140:200] = 1.0
depth[50:150, 200:260] = 2.0

times = []

for _ in range(300):

    start = perf_counter()

    detector.detect(depth, confidence)

    times.append(
        (perf_counter() - start) * 1000
    )

print("\n========== DETECTION BENCHMARK ==========")
print(f"Mean: {np.mean(times):.4f} ms")
print(f"Median: {np.median(times):.4f} ms")
print(f"P95: {np.percentile(times, 95):.4f} ms")
print(f"Maximum: {np.max(times):.4f} ms")
