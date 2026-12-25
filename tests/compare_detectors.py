import sys
from pathlib import Path
from datetime import datetime
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detection.obstacles import ObstacleDetector
from detection.obstacles_v2 import AdaptiveObstacleDetector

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
    )
}

output = ROOT / "docs/validation"

stamp = datetime.now().strftime(
    "%Y%m%d-%H%M%S"
)

rng = np.random.default_rng(42)

palette = rng.integers(
    50, 256, (64001, 3),
    dtype=np.uint8
)

palette[0] = 0


def annotate(left, result, title):

    image = cv2.cvtColor(
        left, cv2.COLOR_GRAY2BGR
    )

    for obstacle in result.obstacles:

        x1, y1, x2, y2 = obstacle.bbox

        color = tuple(
            int(v)
            for v in palette[obstacle.identifier]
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
            (x1, max(25, y1-4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4, color, 1
        )

    cv2.putText(
        image, title, (5, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45, (255, 255, 255), 1
    )

    return image


rows = []

for index, path in enumerate(
    sorted(output.glob("21_obstacles_*.npz")),
    start=1
):

    with np.load(path) as data:

        left = data["left"]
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

        print(f"\n{name}")
        print(
            f"Obstacles: {len(result.obstacles)}"
        )

        print(
            "Assigned pixels:",
            np.count_nonzero(result.labels)
        )

        for obstacle in result.obstacles:

            z = depth[
                result.labels
                == obstacle.identifier
            ]

            p05, p95 = np.percentile(
                z, [5, 95]
            )

            print(
                f"ID={obstacle.identifier} | "
                f"Distance={obstacle.distance:.3f} m | "
                f"Median={obstacle.median_depth:.3f} m | "
                f"Area={obstacle.area} px | "
                f"P95-P05={p95-p05:.3f} m"
            )

    timings = {"V1": [], "V2": []}

    for iteration in range(100):

        order = (
            ("V1", "V2")
            if iteration % 2 == 0
            else ("V2", "V1")
        )

        for name in order:

            start = perf_counter()

            detectors[name].detect(
                depth, confidence
            )

            timings[name].append(
                (perf_counter()-start)*1000
            )

    for name, values in timings.items():

        print(
            f"{name} timing | "
            f"Mean={np.mean(values):.3f} ms | "
            f"P95={np.percentile(values,95):.3f} ms"
        )

    row = np.hstack([
        annotate(
            left, results["V1"],
            f"SCENE {index} - V1"
        ),
        annotate(
            left, results["V2"],
            f"SCENE {index} - V2"
        ),
        palette[results["V2"].labels]
    ])

    rows.append(row)

if rows:

    mosaic = np.vstack(rows)

    filename = output / (
        f"22_detector_comparison_{stamp}.png"
    )

    cv2.imwrite(str(filename), mosaic)

    print("\nComparison saved:", filename)

    cv2.imshow(
        "Detector comparison",
        mosaic
    )

    print("Press any key to close.", flush=True)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
