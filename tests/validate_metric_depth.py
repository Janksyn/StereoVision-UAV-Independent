import sys
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.acquisition import StereoCapture
from stereo.rectification import StereoRectifier
from stereo.matching import StereoEstimator, MatchingSettings
from stereo.depth import DepthEstimator

cv2.setNumThreads(2)

reference = 0.920
target = 30
radius = 20

rectifier = StereoRectifier(
    ROOT / "calibration/calibracao_stereo_185mm.npz"
)

matcher = StereoEstimator(MatchingSettings())
estimator = DepthEstimator(rectifier.Q)

output = ROOT / "docs/validation"
output.mkdir(parents=True, exist_ok=True)

window = "Metric depth - 92 cm"
point = None
samples = []
completed = False
scale = 1

def mouse(event, x, y, flags, param):
    global point

    if event == cv2.EVENT_LBUTTONDOWN:
        if point is None and not completed:
            if 0 <= x < 320*scale and 0 <= y < 200*scale:
                point = (x//scale, y//scale)
                print("Measurement started.", flush=True)

def color_depth(depth, valid):
    image = np.zeros(depth.shape, dtype=np.uint8)
    mask = valid & (depth <= 5.0)

    image[mask] = np.clip(
        255*(1-depth[mask]/5.0), 0, 255
    ).astype(np.uint8)

    colored = cv2.applyColorMap(image, cv2.COLORMAP_JET)
    colored[~mask] = 0
    return colored

cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(window, mouse)

print("Waiting for synchronization...", flush=True)

with StereoCapture() as capture:

    capture.read()

    while True:

        frame = capture.read()

        left, right = rectifier.rectify(
            frame.left, frame.right
        )

        left = left[100:300, 160:480]
        right = right[100:300, 160:480]

        result = matcher.estimate(left, right)

        raw = estimator.estimate(result.left)
        wls = estimator.estimate(result.refined)

        confidence = result.confidence >= 128

        valid_raw = confidence & np.isfinite(raw)
        valid_wls = confidence & np.isfinite(wls)

        panels = [
            cv2.cvtColor(left, cv2.COLOR_GRAY2BGR),
            color_depth(raw, valid_raw),
            color_depth(wls, valid_wls)
        ]

        if point is not None:

            x, y = point

            x1 = max(0, x-radius)
            x2 = min(320, x+radius+1)
            y1 = max(0, y-radius)
            y2 = min(200, y+radius+1)

            region = np.s_[y1:y2, x1:x2]

            mask = (
                valid_raw[region]
                & valid_wls[region]
            )

            for panel in panels:
                cv2.rectangle(
                    panel,
                    (x1, y1),
                    (x2-1, y2-1),
                    (0, 255, 0), 1
                )

            if not completed:

                if np.count_nonzero(mask) >= 20:

                    samples.append((
                        np.median(raw[region][mask]),
                        np.median(wls[region][mask]),
                        100*np.mean(mask)
                    ))

                    print(
                        f"Valid frames: {len(samples)}/{target}",
                        flush=True
                    )

                if len(samples) >= target:

                    values = np.asarray(samples)

                    lines = [
                        "========== METRIC VALIDATION ==========",
                        f"Reference: {reference:.3f} m",
                        f"Frames: {len(samples)}",
                        f"ROI center: {point}",
                        f"Coverage: {np.mean(values[:,2]):.2f}%"
                    ]

                    for i, name in enumerate(("RAW", "WLS")):

                        data = values[:, i]
                        error = data-reference

                        lines.extend([
                            f"\n{name}",
                            f"Mean: {np.mean(data):.4f} m",
                            f"Median: {np.median(data):.4f} m",
                            f"Bias: {np.mean(error)*1000:+.2f} mm",
                            f"MAE: {np.mean(np.abs(error))*1000:.2f} mm",
                            f"RMSE: {np.sqrt(np.mean(error**2))*1000:.2f} mm",
                            f"STD: {np.std(data,ddof=1)*1000:.2f} mm"
                        ])

                    stamp = datetime.now().strftime(
                        "%Y%m%d-%H%M%S"
                    )

                    report = output / f"10_metric_92cm_{stamp}.txt"

                    report.write_text(
                        "\n".join(lines)+"\n"
                    )

                    print("\n".join(lines))
                    print("\nMEASUREMENT COMPLETE")
                    print("Report:", report, flush=True)

                    completed = True

                    cv2.imwrite(
                        str(report.with_suffix(".png")),
                        np.hstack(panels)
                    )

        for panel, title in zip(
            panels, ("LEFT", "RAW DEPTH", "WLS DEPTH")
        ):
            cv2.putText(
                panel, title, (5, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1
            )

        mosaic = cv2.resize(
            np.hstack(panels),
            None, fx=scale, fy=scale,
            interpolation=cv2.INTER_NEAREST
        )

        footer = np.zeros(
            (60, mosaic.shape[1], 3),
            dtype=np.uint8
        )

        if completed:
            message = "COMPLETE - PRESS Q"
        elif point is None:
            message = "CLICK ON THE SOLAR PANEL IN THE LEFT IMAGE"
        else:
            message = f"MEASURING: {len(samples)}/{target}"

        cv2.putText(
            footer, message, (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

        cv2.imshow(window, np.vstack((mosaic, footer)))

        key = cv2.waitKey(1) & 0xFF

        if key in (27, ord("q"), ord("Q")):
            break

        if key in (ord("r"), ord("R")) and not completed:
            point = None
            samples = []

cv2.destroyAllWindows()
