import sys
from pathlib import Path
from time import perf_counter, process_time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.acquisition import StereoCapture
from stereo.rectification import StereoRectifier
from stereo.matching import StereoEstimator, MatchingSettings
from stereo.depth import DepthEstimator

cv2.setNumThreads(2)

rectifier = StereoRectifier(
    ROOT / "calibration/calibracao_stereo_185mm.npz"
)

matcher = StereoEstimator(MatchingSettings())
depth_estimator = DepthEstimator(rectifier.Q)

measurements = {
    name: []
    for name in (
        "acquisition",
        "rectification",
        "matching",
        "refinement",
        "depth",
        "processing",
        "cycle"
    )
}

raw_coverage = []
wls_coverage = []
common_coverage = []
depth_difference = []
offsets = []

discarded = 0
target = 300

print("Waiting for synchronization...", flush=True)

with StereoCapture() as capture:

    capture.read()

    print("Starting integrated validation...", flush=True)

    cpu_start = process_time()
    wall_start = perf_counter()

    for index in range(target):

        cycle_start = perf_counter()

        frame = capture.read()

        processing_start = perf_counter()

        left, right = rectifier.rectify(
            frame.left, frame.right
        )

        left = left[100:300, 160:480]
        right = right[100:300, 160:480]

        matching_start = perf_counter()

        result = matcher.estimate(left, right)

        depth_start = perf_counter()

        raw = depth_estimator.estimate(result.left)
        refined = depth_estimator.estimate(result.refined)

        depth_end = perf_counter()

        confident = result.confidence >= 128

        valid_raw = (
            confident
            & np.isfinite(raw)
            & (raw <= 5.0)
        )

        valid_wls = (
            confident
            & np.isfinite(refined)
            & (refined <= 5.0)
        )

        common = valid_raw & valid_wls

        raw_coverage.append(
            100 * np.mean(valid_raw)
        )

        wls_coverage.append(
            100 * np.mean(valid_wls)
        )

        common_coverage.append(
            100 * np.mean(common)
        )

        if np.any(common):

            depth_difference.append(
                np.mean(
                    np.abs(raw[common] - refined[common])
                )
            )

        offsets.append(abs(frame.offset_us))
        discarded += frame.discarded

        measurements["acquisition"].append(
            (processing_start - cycle_start) * 1000
        )

        measurements["rectification"].append(
            (matching_start - processing_start) * 1000
        )

        measurements["matching"].append(
            result.matching_ms
        )

        measurements["refinement"].append(
            result.refinement_ms
        )

        measurements["depth"].append(
            (depth_end - depth_start) * 1000
        )

        measurements["processing"].append(
            (depth_end - processing_start) * 1000
        )

        measurements["cycle"].append(
            (perf_counter() - cycle_start) * 1000
        )

        if (index + 1) % 30 == 0:

            print(
                f"Pairs: {index+1}/{target} | "
                f"RAW: {raw_coverage[-1]:.2f}% | "
                f"WLS: {wls_coverage[-1]:.2f}% | "
                f"Processing: "
                f"{measurements['processing'][-1]:.2f} ms",
                flush=True
            )

    elapsed = perf_counter() - wall_start
    cpu_elapsed = process_time() - cpu_start

print("\n========== INTEGRATED VALIDATION ==========")

print(f"Accepted pairs: {target}")
print(f"Elapsed: {elapsed:.3f} s")
print(f"Effective FPS: {target/elapsed:.3f}")
print(f"CPU utilization: {100*cpu_elapsed/elapsed:.2f}%")
print(f"Discarded requests: {discarded}")

print(f"\n{'Stage':<20}{'Mean(ms)':>12}{'P95(ms)':>12}")

for name, values in measurements.items():

    print(
        f"{name:<20}"
        f"{np.mean(values):>12.4f}"
        f"{np.percentile(values,95):>12.4f}"
    )

print("\n========== DEPTH COMPARISON ==========")

print(f"RAW coverage: {np.mean(raw_coverage):.2f}%")
print(f"WLS coverage: {np.mean(wls_coverage):.2f}%")
print(f"Common coverage: {np.mean(common_coverage):.2f}%")

if depth_difference:

    print(
        f"Mean per-frame depth difference: "
        f"{np.mean(depth_difference)*1000:.3f} mm"
    )

else:

    print("No common valid depth pixels")

print("\n========== SYNCHRONIZATION ==========")

print(f"P95 offset: {np.percentile(offsets,95):.3f} us")
print(f"Maximum offset: {np.max(offsets):.3f} us")

print("\nVALIDATION COMPLETE")
