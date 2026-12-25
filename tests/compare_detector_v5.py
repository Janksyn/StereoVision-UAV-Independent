import sys
from pathlib import Path
from datetime import datetime
from time import perf_counter, process_time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detection.obstacles_v4 import SinglePassObstacleDetector
from detection.obstacles_v5 import FragmentMergingDetector

cv2.setNumThreads(2)

with np.load(
    ROOT / "calibration/stereo_20261223-204406.npz"
) as calibration:

    P1 = calibration["P1"].copy()

detectors = {
    "V4": SinglePassObstacleDetector(
        P1, origin=(160, 100)
    ),
    "V5": FragmentMergingDetector(
        P1, origin=(160, 100)
    )
}

rng = np.random.default_rng(42)

palette = rng.integers(
    50, 256,
    (64001, 3),
    dtype=np.uint8
)

palette[0] = 0

output = ROOT / "docs/validation"

paths = sorted(
    output.glob("21_obstacles_*.npz")
)

if not paths:
    raise RuntimeError("No saved scenes found")

aggregate = {
    name: {"wall": [], "cpu": []}
    for name in detectors
}

rows = []

all_passed = True


def annotate(left, result, title):

    image = cv2.cvtColor(
        left, cv2.COLOR_GRAY2BGR
    )

    for obstacle in result.obstacles:

        x1, y1, x2, y2 = obstacle.bbox

        color = tuple(
            int(v)
            for v in palette[
                obstacle.identifier
            ]
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color, 1
        )

        cv2.putText(
            image,
            f"{obstacle.distance:.2f}m",
            (x1, max(28, y1-4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4, color, 1
        )

    cv2.rectangle(
        image, (0, 0), (319, 22),
        (0, 0, 0), -1
    )

    cv2.putText(
        image, title, (5, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45, (255, 255, 255), 1
    )

    return image


for index, path in enumerate(
    paths, start=1
):

    with np.load(path) as data:

        left = data["left"]
        depth = data["depth"]
        confidence = data["confidence"]

    print("\n" + "=" * 65)
    print(f"SCENE {index}: {path.name}")

    results = {
        name: detector.detect(
            depth, confidence
        )
        for name, detector in detectors.items()
    }

    a = results["V4"]
    b = results["V5"]

    for name, result in results.items():

        print(f"\n{name}")
        print(
            "Obstacles:",
            len(result.obstacles)
        )

        print(
            "Assigned pixels:",
            np.count_nonzero(result.labels)
        )

        for obstacle in result.obstacles:

            print(
                f"ID={obstacle.identifier} | "
                f"Area={obstacle.area} px | "
                f"Distance={obstacle.distance:.4f} m | "
                f"Median={obstacle.median_depth:.4f} m | "
                f"BBox={obstacle.bbox}"
            )

    print("\nMERGED COMPONENTS")

    for obstacle in b.obstacles:

        mask = (
            b.labels == obstacle.identifier
        )

        previous = np.unique(
            a.labels[mask]
        )

        previous = previous[previous != 0]

        if len(previous) > 1:

            print(
                f"V4 IDs={previous.tolist()} "
                f"-> V5 ID={obstacle.identifier} | "
                f"Area={obstacle.area} px"
            )

    preserved_components = all(
        len(np.unique(
            b.labels[a.labels == obj.identifier]
        )) == 1
        for obj in a.obstacles
    )

    checks = {
        "Assigned pixels preserved":
            np.array_equal(
                a.labels > 0,
                b.labels > 0
            ),

        "Valid mask preserved":
            np.array_equal(
                a.valid, b.valid
            ),

        "Unknown mask preserved":
            np.array_equal(
                a.unknown, b.unknown
            ),

        "Original components not split":
            preserved_components
    }

    print("\nVALIDATION")

    for name, passed in checks.items():

        print(f"{name}: {passed}")

    all_passed &= all(checks.values())

    timings = {
        name: {"wall": [], "cpu": []}
        for name in detectors
    }

    for detector in detectors.values():

        for _ in range(10):

            detector.detect(
                depth, confidence
            )

    for _ in range(150):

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

    rows.append(
        np.hstack([
            annotate(
                left, a,
                f"SCENE {index} - V4"
            ),
            annotate(
                left, b,
                f"SCENE {index} - V5"
            ),
            palette[b.labels]
        ])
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

for metric in ("wall", "cpu"):

    change = 100 * (
        np.mean(aggregate["V5"][metric])
        / np.mean(aggregate["V4"][metric])
        - 1
    )

    print(
        f"V5 {metric.upper()} change "
        f"vs V4: {change:+.2f}%"
    )

print(
    "\nAll preservation checks:",
    "PASS" if all_passed else "FAIL"
)

mosaic = np.vstack(rows)

stamp = datetime.now().strftime(
    "%Y%m%d-%H%M%S"
)

filename = output / (
    f"26_fragment_merging_{stamp}.png"
)

cv2.imwrite(str(filename), mosaic)

print("Comparison saved:", filename)

cv2.imshow(
    "V4 versus V5",
    mosaic
)

print("Press any key to close.", flush=True)

cv2.waitKey(0)
cv2.destroyAllWindows()

if not all_passed:
    sys.exit(1)
