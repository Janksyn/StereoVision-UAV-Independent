import sys
import csv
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

TARGET = 30
RADIUS = 20
CONFIDENCE = 128
MIN_PIXELS = 20
WIDTH = 320
HEIGHT = 200

calibration = ROOT / "calibration/stereo_20261223-204406.npz"

rectifier = StereoRectifier(calibration)
matcher = StereoEstimator(MatchingSettings())
estimator = DepthEstimator(rectifier.Q)

stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
output = ROOT / "docs/validation" / f"19_metric_{stamp}"
output.mkdir(parents=True, exist_ok=False)

window = "Stereo - Metric validation"

point = None
reference = None
recording = False
samples = []
datasets = []
summary = []
measurement = 0


def ask_distance():
    while True:
        try:
            text = input(
                "\nDistancia medida em cm (0 para encerrar): "
            ).strip().replace(",", ".")

            value = float(text)

            if not np.isfinite(value) or value < 0:
                raise ValueError

            if value == 0:
                return None

            return value / 100.0

        except ValueError:
            print("Informe uma distancia valida.")


def mouse(event, x, y, flags, param):
    global point

    if recording:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        if 0 <= x < WIDTH and 0 <= y < HEIGHT:
            point = (x, y)
            print(
                f"ROI selecionada: {point}. "
                "Pressione S para capturar.",
                flush=True
            )


def gray_panel(image):
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def color_disparity(disparity, right=False):
    d = disparity.astype(np.float32) / 16.0

    if right:
        d = -d

    valid = (d > 0) & (d <= 128)

    image = np.zeros(d.shape, dtype=np.uint8)
    image[valid] = np.clip(
        d[valid] * 255.0 / 128.0,
        0, 255
    ).astype(np.uint8)

    colored = cv2.applyColorMap(
        image, cv2.COLORMAP_JET
    )
    colored[~valid] = 0
    return colored


def color_depth(depth, valid):
    image = np.zeros(depth.shape, dtype=np.uint8)

    mask = (
        valid
        & np.isfinite(depth)
        & (depth > 0)
        & (depth <= 5.0)
    )

    image[mask] = np.clip(
        255 * (1 - depth[mask] / 5.0),
        0, 255
    ).astype(np.uint8)

    colored = cv2.applyColorMap(
        image, cv2.COLORMAP_JET
    )
    colored[~mask] = 0

    return colored


def statistics(values, ref):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            "valid_frames": 0,
            "mean_m": np.nan,
            "median_m": np.nan,
            "bias_mm": np.nan,
            "mae_mm": np.nan,
            "rmse_mm": np.nan,
            "std_mm": np.nan
        }

    error = values - ref

    return {
        "valid_frames": len(values),
        "mean_m": float(np.mean(values)),
        "median_m": float(np.median(values)),
        "bias_mm": float(np.mean(error) * 1000),
        "mae_mm": float(np.mean(np.abs(error)) * 1000),
        "rmse_mm": float(
            np.sqrt(np.mean(error**2)) * 1000
        ),
        "std_mm": float(
            np.std(values, ddof=1) * 1000
        ) if len(values) > 1 else np.nan
    }


def write_summary():
    if not summary:
        return

    with (output / "summary.csv").open(
        "w", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summary[0].keys())
        )

        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "========== CONSOLIDATED METRIC VALIDATION ==========",
        f"Calibration: {calibration.name}",
        f"Confidence threshold: {CONFIDENCE}",
        f"Frames per measurement: {TARGET}",
        ""
    ]

    for row in summary:
        lines.append(
            f"Measurement {row['measurement']:02d} | "
            f"Reference={row['reference_m']:.3f} m | "
            f"{row['method']} | "
            f"Valid={row['valid_frames']}/{TARGET} | "
            f"Coverage={row['coverage_pct']:.2f}% | "
            f"Bias={row['bias_mm']:+.2f} mm | "
            f"MAE={row['mae_mm']:.2f} mm | "
            f"RMSE={row['rmse_mm']:.2f} mm | "
            f"STD={row['std_mm']:.2f} mm"
        )

    (output / "summary.txt").write_text(
        "\n".join(lines) + "\n"
    )


def save_measurement(mosaic, roi):
    values = np.asarray(samples, dtype=np.float64)

    prefix = output / f"measurement_{measurement:02d}"

    lines = [
        "========== METRIC VALIDATION ==========",
        f"Measurement: {measurement}",
        f"Calibration: {calibration.name}",
        f"Reference: {reference:.4f} m",
        f"Captured frames: {len(samples)}",
        f"ROI: {roi}",
        f"Confidence threshold: {CONFIDENCE}",
        f"Minimum common valid pixels: {MIN_PIXELS}",
        f"Common coverage: {np.mean(values[:, 2]):.2f}%"
    ]

    for i, name in enumerate(("RAW", "WLS")):
        stats = statistics(values[:, i], reference)

        lines.append(f"\n{name}")

        for key, value in stats.items():
            lines.append(f"{key}: {value:.4f}")

        summary.append({
            "measurement": measurement,
            "reference_m": reference,
            "method": name,
            "captured_frames": len(samples),
            "coverage_pct": float(np.mean(values[:, 2])),
            **stats
        })

    prefix.with_suffix(".txt").write_text(
        "\n".join(lines) + "\n"
    )

    np.savez_compressed(
        prefix.with_suffix(".npz"),
        reference=reference,
        roi=np.asarray(roi),
        samples=values,
        calibration=calibration.name,
        raw_left=np.stack([d[0] for d in datasets]),
        raw_right=np.stack([d[1] for d in datasets]),
        rectified_left=np.stack([d[2] for d in datasets]),
        rectified_right=np.stack([d[3] for d in datasets]),
        disparity_raw=np.stack([d[4] for d in datasets]),
        disparity_right=np.stack([d[5] for d in datasets]),
        disparity_wls=np.stack([d[6] for d in datasets]),
        confidence=np.stack([d[7] for d in datasets]),
        depth_raw=np.stack([d[8] for d in datasets]),
        depth_wls=np.stack([d[9] for d in datasets])
    )

    cv2.imwrite(
        str(prefix.with_suffix(".png")),
        mosaic
    )

    write_summary()

    print("\n".join(lines), flush=True)
    print("\nMEASUREMENT COMPLETE", flush=True)
    print("Saved:", prefix, flush=True)


print("Calibration:", calibration)
print("Output:", output)
print("Baseline:", rectifier.baseline)
print("Focal length:", rectifier.focal_length)

reference = ask_distance()

if reference is None:
    sys.exit(0)

cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(window, mouse)

print("Waiting for synchronization...", flush=True)

try:
    with StereoCapture() as capture:

        capture.read()

        while True:

            frame = capture.read()

            full_left, full_right = rectifier.rectify(
                frame.left, frame.right
            )

            left = full_left[100:300, 160:480]
            right = full_right[100:300, 160:480]

            result = matcher.estimate(left, right)

            raw = estimator.estimate(result.left)
            wls = estimator.estimate(result.refined)

            confidence = result.confidence >= CONFIDENCE

            valid_raw = confidence & np.isfinite(raw)
            valid_wls = confidence & np.isfinite(wls)

            common = valid_raw & valid_wls

            confidence_image = np.clip(
                result.confidence, 0, 255
            ).astype(np.uint8)

            panels = [
                gray_panel(left),
                gray_panel(right),
                color_disparity(result.left),
                color_disparity(result.right, right=True),
                color_disparity(result.refined),
                gray_panel(confidence_image),
                color_depth(raw, valid_raw),
                color_depth(wls, valid_wls),
                gray_panel(common.astype(np.uint8) * 255)
            ]

            titles = [
                "LEFT - SELECT ROI",
                "RIGHT",
                "RAW DISPARITY",
                "RIGHT DISPARITY",
                "WLS DISPARITY",
                "CONFIDENCE",
                "RAW DEPTH",
                "WLS DEPTH",
                "COMMON VALID MASK"
            ]

            roi = None

            if point is not None:

                x, y = point

                x1 = max(0, x - RADIUS)
                x2 = min(WIDTH, x + RADIUS + 1)
                y1 = max(0, y - RADIUS)
                y2 = min(HEIGHT, y + RADIUS + 1)

                roi = (x1, y1, x2, y2)
                region = np.s_[y1:y2, x1:x2]

                mask = common[region]

                coverage = 100 * np.mean(mask)
                count = np.count_nonzero(mask)

                for index in (0, 2, 4, 5, 6, 7, 8):
                    cv2.rectangle(
                        panels[index],
                        (x1, y1),
                        (x2 - 1, y2 - 1),
                        (0, 255, 0), 1
                    )

                if recording:

                    if count >= MIN_PIXELS:
                        raw_value = np.median(
                            raw[region][mask]
                        )
                        wls_value = np.median(
                            wls[region][mask]
                        )
                    else:
                        raw_value = np.nan
                        wls_value = np.nan

                    samples.append((
                        raw_value,
                        wls_value,
                        coverage
                    ))

                    datasets.append((
                        frame.left.copy(),
                        frame.right.copy(),
                        full_left.copy(),
                        full_right.copy(),
                        result.left.copy(),
                        result.right.copy(),
                        result.refined.copy(),
                        result.confidence.copy(),
                        raw.copy(),
                        wls.copy()
                    ))

                    print(
                        f"Capture {len(samples)}/{TARGET} | "
                        f"Coverage={coverage:.2f}% | "
                        f"RAW={raw_value:.4f} m | "
                        f"WLS={wls_value:.4f} m",
                        flush=True
                    )

            for panel, title in zip(panels, titles):
                cv2.putText(
                    panel, title, (5, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43, (255, 255, 255), 1
                )

            mosaic = np.vstack([
                np.hstack(panels[0:3]),
                np.hstack(panels[3:6]),
                np.hstack(panels[6:9])
            ])

            footer = np.zeros(
                (70, mosaic.shape[1], 3),
                dtype=np.uint8
            )

            if recording:
                message = (
                    f"CAPTURING {len(samples)}/{TARGET}"
                )
            elif point is None:
                message = "CLICK ON PANEL TO SELECT ROI"
            else:
                message = "READY - PRESS S TO CAPTURE"

            cv2.putText(
                footer,
                f"Reference: {reference * 100:.2f} cm",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 1
            )

            cv2.putText(
                footer,
                message + " | R: RESET ROI | Q: QUIT",
                (10, 53),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 0), 1
            )

            display = np.vstack((mosaic, footer))
            cv2.imshow(window, display)

            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q"), ord("Q")):
                if recording:
                    print(
                        "Incomplete measurement discarded.",
                        flush=True
                    )
                break

            if recording and len(samples) >= TARGET:

                measurement += 1
                save_measurement(display, roi)

                recording = False
                samples = []
                datasets = []
                point = None

                reference = ask_distance()

                if reference is None:
                    break

                continue

            if not recording:

                if key in (ord("r"), ord("R")):
                    point = None

                if key in (ord("s"), ord("S")):
                    if point is not None:
                        samples = []
                        datasets = []
                        recording = True
                        print(
                            "Measurement started.",
                            flush=True
                        )
                    else:
                        print(
                            "Select ROI first.",
                            flush=True
                        )

finally:
    cv2.destroyAllWindows()
    write_summary()

    print("\n========== EXPERIMENT FINISHED ==========")
    print("Completed measurements:", measurement)
    print("Results directory:", output)
