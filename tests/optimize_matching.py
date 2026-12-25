import sys
import csv
from pathlib import Path
from datetime import datetime
from dataclasses import replace
from time import process_time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.acquisition import StereoCapture
from stereo.rectification import StereoRectifier
from stereo.matching import StereoEstimator, MatchingSettings
from stereo.depth import DepthEstimator

cv2.setNumThreads(2)

REFERENCE = 0.920
FRAMES = 30
RADIUS = 20

rectifier = StereoRectifier(
    ROOT / "calibration/calibracao_stereo_185mm.npz"
)

depth_estimator = DepthEstimator(rectifier.Q)

base = MatchingSettings()
point = None
pairs = []

window = "Click on checkerboard"

def mouse(event, x, y, flags, param):
    global point

    if event == cv2.EVENT_LBUTTONDOWN:
        if 0 <= x < 320 and 0 <= y < 200:
            point = (x, y)

cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(window, mouse)

print("Waiting for synchronization...", flush=True)

with StereoCapture() as capture:

    capture.read()

    while len(pairs) < FRAMES:

        frame = capture.read()

        left, right = rectifier.rectify(
            frame.left, frame.right
        )

        left = left[100:300, 160:480].copy()
        right = right[100:300, 160:480].copy()

        preview = cv2.cvtColor(
            left, cv2.COLOR_GRAY2BGR
        )

        if point is not None:

            x, y = point

            cv2.rectangle(
                preview,
                (max(0, x-RADIUS), max(0, y-RADIUS)),
                (min(319, x+RADIUS), min(199, y+RADIUS)),
                (0, 255, 0), 1
            )

            pairs.append((left, right))

            message = f"Capturing {len(pairs)}/{FRAMES}"

        else:

            message = "Click on checkerboard"

        cv2.putText(
            preview, message, (5, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45, (0, 255, 0), 1
        )

        cv2.imshow(window, preview)

        key = cv2.waitKey(1) & 0xFF

        if key in (27, ord("q"), ord("Q")):
            cv2.destroyAllWindows()
            sys.exit(0)

cv2.destroyAllWindows()

x, y = point

region = np.s_[
    max(0, y-RADIUS):min(200, y+RADIUS+1),
    max(0, x-RADIUS):min(320, x+RADIUS+1)
]

output = ROOT / "docs/validation"
output.mkdir(parents=True, exist_ok=True)

stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

report = output / f"11_optimization_{stamp}.csv"
dataset = output / f"11_dataset_{stamp}.npz"

np.savez_compressed(
    dataset,
    left=np.stack([p[0] for p in pairs]),
    right=np.stack([p[1] for p in pairs]),
    point=np.asarray(point),
    reference=REFERENCE,
    radius=RADIUS
)

variations = {
    "window_size": [3, 5, 7, 9],
    "uniqueness": [0, 5, 15],
    "speckle_area": [0, 25, 50],
    "speckle_tolerance": [1, 4, 8],
    "consistency_limit": [2, 5, -1],
    "derivative_limit": [15, 63],
    "regularization": [2000., 4000., 16000., 32000.],
    "edge_sensitivity": [0.8, 1.0, 2.0]
}

cases = [("BASELINE", base, 128)]

for parameter, values in variations.items():

    for value in values:

        settings = replace(
            base, **{parameter: value}
        )

        cases.append((
            f"{parameter}={value}",
            settings,
            128
        ))

for confidence in (0, 64, 192):

    cases.append((
        f"confidence={confidence}",
        base,
        confidence
    ))

fields = [
    "configuration",
    "method",
    "accepted_frames",
    "coverage_pct",
    "common_coverage_pct",
    "mean_m",
    "bias_mm",
    "mae_mm",
    "rmse_mm",
    "std_mm",
    "cpu_ms"
]

results = []

print("\n========== AUTOMATIC OPTIMIZATION ==========")
print(f"Reference: {REFERENCE:.3f} m")
print(f"ROI center: {point}")
print(f"Captured pairs: {len(pairs)}")
print(f"Configurations: {len(cases)}")
print(f"Dataset: {dataset}\n")

with report.open("w", newline="") as file:

    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()

    for index, (name, settings, threshold) in enumerate(cases):

        matcher = StereoEstimator(settings)

        measurements = {
            "RAW": [],
            "WLS": []
        }

        coverage = {
            "RAW": [],
            "WLS": []
        }

        common_coverage = []
        cpu_times = []

        for left, right in pairs:

            start = process_time()

            result = matcher.estimate(left, right)

            raw = depth_estimator.estimate(result.left)
            wls = depth_estimator.estimate(result.refined)

            cpu_times.append(
                (process_time()-start)*1000
            )

            confidence = (
                result.confidence[region] >= threshold
            )

            raw = raw[region]
            wls = wls[region]

            valid_raw = confidence & np.isfinite(raw)
            valid_wls = confidence & np.isfinite(wls)

            common = valid_raw & valid_wls

            common_coverage.append(
                100*np.mean(common)
            )

            for method, depth, valid in (
                ("RAW", raw, valid_raw),
                ("WLS", wls, valid_wls)
            ):

                coverage[method].append(
                    100*np.mean(valid)
                )

                if np.count_nonzero(valid) >= 20:

                    measurements[method].append(
                        float(np.median(depth[valid]))
                    )

        print(
            f"[{index+1}/{len(cases)}] {name}",
            flush=True
        )

        for method in ("RAW", "WLS"):

            values = np.asarray(
                measurements[method]
            )

            error = values - REFERENCE

            row = {
                "configuration": name,
                "method": method,
                "accepted_frames": len(values),
                "coverage_pct": np.mean(coverage[method]),
                "common_coverage_pct": np.mean(common_coverage),
                "mean_m": np.mean(values) if len(values) else np.nan,
                "bias_mm": np.mean(error)*1000 if len(values) else np.nan,
                "mae_mm": np.mean(np.abs(error))*1000 if len(values) else np.nan,
                "rmse_mm": np.sqrt(np.mean(error**2))*1000 if len(values) else np.nan,
                "std_mm": np.std(values, ddof=1)*1000 if len(values)>1 else np.nan,
                "cpu_ms": np.mean(cpu_times)
            }

            writer.writerow(row)
            results.append(row)

            print(
                f"  {method:3s} | "
                f"Frames: {len(values):2d}/30 | "
                f"Coverage: {row['coverage_pct']:6.2f}% | "
                f"MAE: {row['mae_mm']:8.2f} mm | "
                f"STD: {row['std_mm']:8.2f} mm | "
                f"CPU: {row['cpu_ms']:6.2f} ms",
                flush=True
            )

        file.flush()

print("\n========== HIGHEST COVERAGE ==========")

complete = [
    row for row in results
    if row["accepted_frames"] == FRAMES
]

for row in sorted(
    complete,
    key=lambda row: row["coverage_pct"],
    reverse=True
)[:10]:

    print(
        f"{row['configuration']:25s} "
        f"{row['method']:3s} | "
        f"Coverage: {row['coverage_pct']:6.2f}% | "
        f"MAE: {row['mae_mm']:8.2f} mm | "
        f"STD: {row['std_mm']:8.2f} mm"
    )

print("\n========== LOWEST MAE ==========")

for row in sorted(
    complete,
    key=lambda row: row["mae_mm"]
)[:10]:

    print(
        f"{row['configuration']:25s} "
        f"{row['method']:3s} | "
        f"MAE: {row['mae_mm']:8.2f} mm | "
        f"Coverage: {row['coverage_pct']:6.2f}% | "
        f"STD: {row['std_mm']:8.2f} mm"
    )

print("\nOPTIMIZATION COMPLETE")
print("Report:", report)
print("Dataset:", dataset)
