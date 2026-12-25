import sys
from pathlib import Path
from datetime import datetime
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

FRAMES = 30
REFERENCE = 0.920
RADIUS = 20

rectifier = StereoRectifier(
    ROOT / "calibration/calibracao_stereo_185mm.npz"
)

depth = DepthEstimator(rectifier.Q)

point = None
pairs = []

window = "Crop validation"

def mouse(event, x, y, flags, param):
    global point
    if event == cv2.EVENT_LBUTTONDOWN and point is None:
        if 160 <= x < 480 and 0 <= y < 200:
            point = (x, y)

cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(window, mouse)

with StereoCapture() as capture:

    capture.read()

    while len(pairs) < FRAMES:

        frame = capture.read()

        left, right = rectifier.rectify(
            frame.left, frame.right
        )

        left = left[100:300, :].copy()
        right = right[100:300, :].copy()

        preview = cv2.cvtColor(
            left, cv2.COLOR_GRAY2BGR
        )

        cv2.rectangle(
            preview, (160, 0), (479, 199),
            (255, 255, 0), 1
        )

        if point is not None:

            x, y = point

            pairs.append((left, right))

            cv2.rectangle(
                preview,
                (x-RADIUS, max(0, y-RADIUS)),
                (x+RADIUS, min(199, y+RADIUS)),
                (0, 255, 0), 1
            )

            text = f"Capturing {len(pairs)}/{FRAMES}"

        else:
            text = "Click on checkerboard"

        cv2.putText(
            preview, text, (5, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 0), 1
        )

        cv2.imshow(window, preview)

        if cv2.waitKey(1) & 0xFF in (
            27, ord("q"), ord("Q")
        ):
            cv2.destroyAllWindows()
            sys.exit(0)

cv2.destroyAllWindows()

output = ROOT / "docs/validation"
stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

np.savez_compressed(
    output / f"13_fullwidth_dataset_{stamp}.npz",
    left=np.stack([p[0] for p in pairs]),
    right=np.stack([p[1] for p in pairs]),
    point=np.asarray(point),
    reference=REFERENCE,
    radius=RADIUS
)

x, y = point

xmin = max(160, x-RADIUS)
xmax = min(480, x+RADIUS+1)
ymin = max(0, y-RADIUS)
ymax = min(200, y+RADIUS+1)

lines = []

def log(message):
    print(message, flush=True)
    lines.append(str(message))

log("========== CROP VALIDATION ==========")
log(f"Reference: {REFERENCE:.3f} m")
log(f"ROI center: {point}")

for start, end in (
    (160, 480),
    (80, 560),
    (0, 640)
):

    matcher = StereoEstimator(
        MatchingSettings(derivative_limit=63)
    )

    matcher.refiner.setLRCthresh(48)
    matcher.refiner.setDepthDiscontinuityRadius(0)

    region = np.s_[
        ymin:ymax,
        xmin-start:xmax-start
    ]

    coverage = []
    zero = []
    cpu = []
    raw_values = []
    wls_values = []

    for left, right in pairs:

        left = np.ascontiguousarray(left[:, start:end])
        right = np.ascontiguousarray(right[:, start:end])

        t0 = process_time()

        result = matcher.estimate(left, right)

        raw = depth.estimate(result.left)[region]
        wls = depth.estimate(result.refined)[region]

        cpu.append((process_time()-t0)*1000)

        confidence = result.confidence[region]

        mask = (
            (confidence >= 128)
            & np.isfinite(raw)
            & np.isfinite(wls)
        )

        coverage.append(100*np.mean(mask))
        zero.append(100*np.mean(confidence == 0))

        if np.count_nonzero(mask) >= 20:
            raw_values.append(np.median(raw[mask]))
            wls_values.append(np.median(wls[mask]))

    log(f"\nWIDTH: {end-start}")
    log(f"WLS ROI: {matcher.refiner.getROI()}")
    log(f"Coverage: {np.mean(coverage):.2f}%")
    log(f"Zero confidence: {np.mean(zero):.2f}%")
    log(f"CPU: {np.mean(cpu):.2f} ms")

    for method, values in (
        ("RAW", raw_values),
        ("WLS", wls_values)
    ):

        v = np.asarray(values)

        log(f"\n{method}")
        log(f"Frames: {len(v)}/{FRAMES}")

        if len(v):
            error = v-REFERENCE
            log(f"Mean: {np.mean(v):.4f} m")
            log(f"MAE: {np.mean(np.abs(error))*1000:.2f} mm")
            log(f"RMSE: {np.sqrt(np.mean(error**2))*1000:.2f} mm")

        if len(v) > 1:
            log(f"STD: {np.std(v, ddof=1)*1000:.2f} mm")

report = output / f"13_crop_{stamp}.txt"
report.write_text("\n".join(lines)+"\n")

print("\nVALIDATION COMPLETE")
print("Report:", report)
