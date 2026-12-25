import sys
from pathlib import Path
from time import perf_counter, process_time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.reconstruction import MetricReconstructor
from stereo.depth import DepthEstimator

cv2.setNumThreads(2)

with np.load(
    ROOT / "calibration/calibracao_stereo_185mm.npz",
    allow_pickle=False
) as calibration:

    Q = calibration["Q"].copy()

reconstructor = MetricReconstructor(
    Q, origin=(160, 100)
)

estimator = DepthEstimator(Q)

rng = np.random.default_rng(42)

samples = [
    rng.integers(
        -16, 128 * 16,
        size=(200, 320),
        dtype=np.int16
    )
    for _ in range(20)
]

methods = {
    "XYZ": lambda image:
        reconstructor.reconstruct(image)[:, :, 2],

    "DIRECT_Z": estimator.estimate
}

results = {
    name: {"wall": [], "cpu": []}
    for name in methods
}

errors = []
compared = 0

for image in samples:

    xyz = methods["XYZ"](image)
    direct = methods["DIRECT_Z"](image)

    assert np.array_equal(
        np.isnan(xyz),
        np.isnan(direct)
    )

    valid = np.isfinite(xyz)

    errors.extend(
        np.abs(xyz[valid] - direct[valid])
    )

    compared += np.count_nonzero(valid)

for method in methods.values():

    for image in samples:
        method(image)

for _ in range(20):

    for image in samples:

        for name in rng.permutation(list(methods)):

            cpu_start = process_time()
            wall_start = perf_counter()

            methods[name](image)

            results[name]["wall"].append(
                (perf_counter() - wall_start) * 1000
            )

            results[name]["cpu"].append(
                (process_time() - cpu_start) * 1000
            )

errors = np.asarray(errors)

print("========== DEPTH BENCHMARK ==========")

for name, data in results.items():

    print(f"\n{name}")
    print(f"Measurements: {len(data['wall'])}")
    print(f"Mean wall: {np.mean(data['wall']):.4f} ms")
    print(f"P95 wall: {np.percentile(data['wall'],95):.4f} ms")
    print(f"Mean CPU: {np.mean(data['cpu']):.4f} ms")

print("\n========== NUMERICAL EQUIVALENCE ==========")

print(f"Compared pixels: {compared}")
print(f"MAE: {np.mean(errors)*1000:.6f} mm")
print(f"P95: {np.percentile(errors,95)*1000:.6f} mm")
print(f"Maximum: {np.max(errors)*1000:.6f} mm")
print("Invalid pixel masks: identical")

reduction = 100 * (
    1 - np.mean(results["DIRECT_Z"]["cpu"])
    / np.mean(results["XYZ"]["cpu"])
)

print(f"\nCPU reduction: {reduction:+.2f}%")

print("\n========== OUTPUT MEMORY ==========")
print(f"XYZ: {200*320*3*4/1024:.2f} KiB")
print(f"DIRECT_Z: {200*320*4/1024:.2f} KiB")

print("\nBENCHMARK COMPLETE")
