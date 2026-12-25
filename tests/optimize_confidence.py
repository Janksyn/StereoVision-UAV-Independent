import sys
import csv
from pathlib import Path
from datetime import datetime
from time import process_time
from dataclasses import replace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.matching import StereoEstimator, MatchingSettings
from stereo.depth import DepthEstimator

cv2.setNumThreads(2)

output = ROOT / "docs/validation"

dataset = output / "11_dataset_20261223-182202.npz"

with np.load(dataset, allow_pickle=False) as data:
    left = data["left"].copy()
    right = data["right"].copy()
    x, y = map(int, data["point"])
    radius = int(data["radius"])
    reference = float(data["reference"])

with np.load(
    ROOT / "calibration/calibracao_stereo_185mm.npz"
) as calibration:
    estimator = DepthEstimator(calibration["Q"])

region = np.s_[
    max(0, y-radius):min(200, y+radius+1),
    max(0, x-radius):min(320, x+radius+1)
]

base = MatchingSettings()
probe = StereoEstimator(base)

print("========== EFFECTIVE PARAMETERS ==========")
print("OpenCV:", cv2.__version__)
print("Uniqueness:", probe.primary.getUniquenessRatio())
print("Speckle area:", probe.primary.getSpeckleWindowSize())
print("Consistency:", probe.primary.getDisp12MaxDiff())
print("WLS LRC:", probe.refiner.getLRCthresh())
print("WLS radius:", probe.refiner.getDepthDiscontinuityRadius())

stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
report = output / f"12_confidence_{stamp}.csv"

rows = []

cases = [
    (cap, lrc, rad)
    for cap in (31, 63)
    for lrc in (16, 24, 32, 48, 64, 96)
    for rad in (0, 1, 2, 3)
]

print("\nConfigurations:", len(cases))

fields = [
    "cap", "lrc", "radius", "method",
    "frames", "coverage_pct", "zero_confidence_pct",
    "mean_m", "mae_mm", "rmse_mm", "std_mm", "cpu_ms"
]

with report.open("w", newline="") as file:

    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()

    for index, (cap, lrc, rad) in enumerate(cases):

        settings = replace(
            base, derivative_limit=cap
        )

        matcher = StereoEstimator(settings)

        matcher.refiner.setLRCthresh(lrc)
        matcher.refiner.setDepthDiscontinuityRadius(rad)

        values = {"RAW": [], "WLS": []}
        coverage = []
        zero = []
        cpu = []

        for image_l, image_r in zip(left, right):

            start = process_time()

            result = matcher.estimate(image_l, image_r)

            raw = estimator.estimate(result.left)[region]
            wls = estimator.estimate(result.refined)[region]

            cpu.append(
                (process_time()-start)*1000
            )

            confidence = result.confidence[region]

            zero.append(
                100*np.mean(confidence == 0)
            )

            mask = (
                (confidence >= 128)
                & np.isfinite(raw)
                & np.isfinite(wls)
            )

            coverage.append(100*np.mean(mask))

            if np.count_nonzero(mask) >= 20:

                values["RAW"].append(
                    float(np.median(raw[mask]))
                )

                values["WLS"].append(
                    float(np.median(wls[mask]))
                )

        print(
            f"\n[{index+1}/{len(cases)}] "
            f"CAP={cap} LRC={lrc} RADIUS={rad}",
            flush=True
        )

        for method in ("RAW", "WLS"):

            v = np.asarray(values[method])
            error = v-reference

            row = {
                "cap": cap,
                "lrc": lrc,
                "radius": rad,
                "method": method,
                "frames": len(v),
                "coverage_pct": np.mean(coverage),
                "zero_confidence_pct": np.mean(zero),
                "mean_m": np.mean(v) if len(v) else np.nan,
                "mae_mm": np.mean(np.abs(error))*1000 if len(v) else np.nan,
                "rmse_mm": np.sqrt(np.mean(error**2))*1000 if len(v) else np.nan,
                "std_mm": np.std(v, ddof=1)*1000 if len(v)>1 else np.nan,
                "cpu_ms": np.mean(cpu)
            }

            writer.writerow(row)
            rows.append(row)

            print(
                f"{method} | "
                f"Frames: {len(v)}/30 | "
                f"Coverage: {row['coverage_pct']:.2f}% | "
                f"Zero confidence: {row['zero_confidence_pct']:.2f}% | "
                f"MAE: {row['mae_mm']:.2f} mm | "
                f"STD: {row['std_mm']:.2f} mm",
                flush=True
            )

        file.flush()

complete = [
    r for r in rows
    if r["frames"] == len(left)
]

print("\n========== HIGHEST COVERAGE ==========")

for row in sorted(
    complete,
    key=lambda r: r["coverage_pct"],
    reverse=True
)[:10]:
    print(row)

print("\n========== LOWEST MAE ==========")

for row in sorted(
    complete,
    key=lambda r: r["mae_mm"]
)[:10]:
    print(row)

print("\nOPTIMIZATION COMPLETE")
print("Report:", report)
