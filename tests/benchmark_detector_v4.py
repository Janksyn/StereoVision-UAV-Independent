import sys
from pathlib import Path
from time import perf_counter, process_time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detection.obstacles import ObstacleDetector
from detection.obstacles_v2 import AdaptiveObstacleDetector
from detection.obstacles_v3 import OptimizedObstacleDetector
from detection.obstacles_v4 import SinglePassObstacleDetector

cv2.setNumThreads(2)

with np.load(
    ROOT / "calibration/stereo_20261223-204406.npz"
) as calibration:

    P1 = calibration["P1"].copy()

detectors = {
    "V1": ObstacleDetector(
        P1, origin=(160, 100)
    ),
    "V2": AdaptiveObstacleDetector(
        P1, origin=(160, 100)
    ),
    "V3": OptimizedObstacleDetector(
        P1, origin=(160, 100)
    ),
    "V4": SinglePassObstacleDetector(
        P1, origin=(160, 100)
    )
}

rng = np.random.default_rng(42)

REPETITIONS = 150


def canonical_labels(labels):

    flat = labels.ravel()

    output = np.zeros(
        flat.shape,
        dtype=np.int32
    )

    ids, first = np.unique(
        flat,
        return_index=True
    )

    ordered = ids[np.argsort(first)]

    identifier = 0

    for label in ordered:

        if label == 0:
            continue

        identifier += 1

        output[flat == label] = identifier

    return output.reshape(labels.shape)


def geometry(result):

    records = {}

    for obstacle in result.obstacles:

        pixels = np.flatnonzero(
            result.labels.ravel()
            == obstacle.identifier
        )

        records[int(pixels[0])] = (
            *obstacle.bbox,
            obstacle.area,
            obstacle.distance,
            obstacle.median_depth,
            *obstacle.position,
            obstacle.width,
            obstacle.height
        )

    return records


def equivalent_geometry(first, second):

    a = geometry(first)
    b = geometry(second)

    if a.keys() != b.keys():
        return False

    return all(
        np.allclose(
            a[key],
            b[key],
            rtol=0,
            atol=1e-6
        )
        for key in a
    )


aggregate = {
    name: {"wall": [], "cpu": []}
    for name in detectors
}

all_equivalent = True

paths = sorted(
    (ROOT / "docs/validation").glob(
        "21_obstacles_*.npz"
    )
)

if not paths:
    raise RuntimeError("No saved scenes found")

for index, path in enumerate(
    paths,
    start=1
):

    with np.load(path) as data:

        depth = data["depth"]
        confidence = data["confidence"]

    print("\n" + "=" * 65)
    print(f"SCENE {index}: {path.name}")

    results = {}

    for name, detector in detectors.items():

        result = detector.detect(
            depth, confidence
        )

        results[name] = result

        print(
            f"{name}: "
            f"Obstacles={len(result.obstacles)} | "
            f"Assigned pixels="
            f"{np.count_nonzero(result.labels)}"
        )

    a = results["V3"]
    b = results["V4"]

    checks = {
        "Segmentation": np.array_equal(
            canonical_labels(a.labels),
            canonical_labels(b.labels)
        ),
        "Valid mask": np.array_equal(
            a.valid, b.valid
        ),
        "Unknown mask": np.array_equal(
            a.unknown, b.unknown
        ),
        "Obstacle geometry": equivalent_geometry(
            a, b
        )
    }

    print("\nV3/V4 equivalence:")

    for name, passed in checks.items():

        print(f"{name}: {passed}")

    all_equivalent &= all(checks.values())

    timings = {
        name: {"wall": [], "cpu": []}
        for name in detectors
    }

    for detector in detectors.values():

        for _ in range(10):

            detector.detect(
                depth, confidence
            )

    for _ in range(REPETITIONS):

        for name in rng.permutation(
            list(detectors)
        ):

            wall_start = perf_counter()
            cpu_start = process_time()

            detectors[name].detect(
                depth, confidence
            )

            cpu_ms = (
                process_time() - cpu_start
            ) * 1000

            wall_ms = (
                perf_counter() - wall_start
            ) * 1000

            timings[name]["wall"].append(
                wall_ms
            )

            timings[name]["cpu"].append(
                cpu_ms
            )

    print("\nBENCHMARK")

    for name, values in timings.items():

        wall = np.asarray(values["wall"])
        cpu = np.asarray(values["cpu"])

        aggregate[name]["wall"].extend(wall)
        aggregate[name]["cpu"].extend(cpu)

        print(
            f"{name} | "
            f"Wall mean={wall.mean():.3f} ms | "
            f"P95={np.percentile(wall,95):.3f} ms | "
            f"CPU mean={cpu.mean():.3f} ms"
        )

    reduction = 100 * (
        1 -
        np.mean(timings["V4"]["cpu"])
        / np.mean(timings["V3"]["cpu"])
    )

    print(
        f"V4 CPU reduction vs V3: "
        f"{reduction:.2f}%"
    )

print("\n========== CONSOLIDATED BENCHMARK ==========")

for name, values in aggregate.items():

    wall = np.asarray(values["wall"])
    cpu = np.asarray(values["cpu"])

    print(
        f"{name} | "
        f"Samples={len(wall)} | "
        f"Wall mean={wall.mean():.3f} ms | "
        f"P95={np.percentile(wall,95):.3f} ms | "
        f"CPU mean={cpu.mean():.3f} ms"
    )

for reference in ("V1", "V2", "V3"):

    for metric in ("wall", "cpu"):

        change = 100 * (
            np.mean(aggregate["V4"][metric])
            / np.mean(aggregate[reference][metric])
            - 1
        )

        print(
            f"V4 {metric.upper()} change "
            f"vs {reference}: {change:+.2f}%"
        )

print(
    "\nAll equivalence checks:",
    "PASS" if all_equivalent else "FAIL"
)

if not all_equivalent:
    sys.exit(1)
