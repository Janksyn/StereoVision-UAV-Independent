import sys
from pathlib import Path
from datetime import datetime
from time import perf_counter, process_time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.acquisition import StereoCapture
from stereo.lightweight import LightweightStereo

cv2.setNumThreads(1)

OUTPUT = ROOT / "docs/validation"

CALIBRATION = (
    ROOT / "calibration/stereo_20261223-204406.npz"
)

stereo = LightweightStereo(CALIBRATION)

palette = np.random.default_rng(42).integers(
    50, 256,
    (64001, 3),
    dtype=np.uint8
)

palette[0] = 0

records = {
    "HEADLESS": [],
    "VISUAL": []
}

DURATION = 30

stamp = datetime.now().strftime(
    "%Y%m%d-%H%M%S"
)


def gray_bgr(image):

    return cv2.cvtColor(
        image, cv2.COLOR_GRAY2BGR
    )


def title(image, text):

    image = image.copy()

    cv2.rectangle(
        image, (0, 0), (319, 22),
        (0, 0, 0), -1
    )

    cv2.putText(
        image, text, (5, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43, (255, 255, 255), 1
    )

    return image


def visualize(left, right, disparity, result):

    valid = result.valid

    depth = stereo.depth_image(disparity)

    disparity_display = np.clip(
        disparity.astype(np.float32)
        * 255.0 / (64*16),
        0, 255
    ).astype(np.uint8)

    disparity_color = cv2.applyColorMap(
        disparity_display,
        cv2.COLORMAP_JET
    )

    disparity_color[~valid] = 0

    depth_display = np.zeros(
        depth.shape,
        dtype=np.uint8
    )

    depth_display[valid] = np.clip(
        255 * (
            1 - (
                depth[valid]-stereo.distance_min
            ) / (
                stereo.distance_max-stereo.distance_min
            )
        ),
        0, 255
    ).astype(np.uint8)

    depth_color = cv2.applyColorMap(
        depth_display,
        cv2.COLORMAP_TURBO
    )

    depth_color[~valid] = 0

    segmentation = palette[result.labels]

    segmentation[
        valid & (result.labels == 0)
    ] = (100, 100, 100)

    annotated = gray_bgr(left)

    for obj in result.obstacles:

        x1, y1, x2, y2 = obj.bbox

        color = tuple(
            int(v)
            for v in palette[obj.identifier]
        )

        cv2.rectangle(
            annotated,
            (x1, y1), (x2, y2),
            color, 1
        )

        cv2.putText(
            annotated,
            f"{obj.distance:.2f}m",
            (x1, max(28, y1-4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4, color, 1
        )

    information = np.zeros(
        (200, 320, 3),
        dtype=np.uint8
    )

    lines = [
        "LIGHTWEIGHT STEREO",
        "64 disparities / 1 thread",
        "Range: 1.20 - 20.00 m",
        "WLS disabled",
        f"Obstacles: {len(result.obstacles)}",
        f"Coverage: {100*valid.mean():.1f}%",
        "S: Save / Q: Quit"
    ]

    for i, line in enumerate(lines):

        cv2.putText(
            information,
            line,
            (8, 25+i*24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43, (255, 255, 255), 1
        )

    return np.vstack([
        np.hstack([
            title(gray_bgr(left), "LEFT"),
            title(gray_bgr(right), "RIGHT"),
            title(disparity_color, "DISPARITY")
        ]),
        np.hstack([
            title(
                gray_bgr(valid.astype(np.uint8)*255),
                "VALID"
            ),
            title(
                gray_bgr(result.unknown.astype(np.uint8)*255),
                "UNKNOWN"
            ),
            title(depth_color, "METRIC DEPTH")
        ]),
        np.hstack([
            title(segmentation, "SEGMENTATION"),
            title(annotated, "OBSTACLES"),
            information
        ])
    ])


def summarize(mode):

    rows = records[mode]

    if not rows:
        return ""

    values = np.asarray(rows)

    wall = values[:, 0].sum()
    cpu = values[:, 1].sum()

    lines = [
        "",
        f"========== {mode} ==========",
        f"Frames: {len(rows)}",
        f"FPS: {len(rows)/wall:.3f}",
        f"CPU (one-core equivalent): {100*cpu/wall:.2f}%",
        f"Rectification mean: {values[:,2].mean():.3f} ms",
        f"SGBM mean: {values[:,3].mean():.3f} ms",
        f"Detection mean: {values[:,4].mean():.3f} ms",
        f"Processing mean: {values[:,5].mean():.3f} ms",
        f"Processing P95: {np.percentile(values[:,5],95):.3f} ms",
        f"Visualization mean: {values[:,6].mean():.3f} ms",
        f"Coverage mean: {values[:,7].mean():.2f}%",
        f"Obstacles mean: {values[:,8].mean():.2f}"
    ]

    return "\n".join(lines)


try:

    with StereoCapture() as capture:

        print("Camera warmup...", flush=True)

        for _ in range(30):
            capture.read()

        for mode in ("HEADLESS", "VISUAL"):

            print(
                f"\nStarting {mode}: {DURATION} seconds",
                flush=True
            )

            start = perf_counter()

            while perf_counter()-start < DURATION:

                cycle_start = perf_counter()
                cpu_start = process_time()

                frame = capture.read()

                processing_start = perf_counter()

                t0 = perf_counter()

                left, right = stereo.rectify(
                    frame.left, frame.right
                )

                rect_ms = (
                    perf_counter()-t0
                )*1000

                t0 = perf_counter()

                disparity = stereo.disparity(
                    left, right
                )

                matching_ms = (
                    perf_counter()-t0
                )*1000

                t0 = perf_counter()

                result = stereo.detect(disparity)

                detection_ms = (
                    perf_counter()-t0
                )*1000

                processing_ms = (
                    perf_counter()-processing_start
                )*1000

                visual_ms = 0
                key = -1

                if mode == "VISUAL":

                    t0 = perf_counter()

                    mosaic = visualize(
                        left, right,
                        disparity, result
                    )

                    cv2.imshow(
                        "Lightweight Stereo",
                        mosaic
                    )

                    key = cv2.waitKey(1) & 0xff

                    visual_ms = (
                        perf_counter()-t0
                    )*1000

                records[mode].append((
                    perf_counter()-cycle_start,
                    process_time()-cpu_start,
                    rect_ms,
                    matching_ms,
                    detection_ms,
                    processing_ms,
                    visual_ms,
                    100*result.valid.mean(),
                    len(result.obstacles)
                ))

                if key == ord("s"):

                    name = datetime.now().strftime(
                        "%Y%m%d-%H%M%S-%f"
                    )

                    cv2.imwrite(
                        str(OUTPUT / (
                            f"32_lightweight_{name}.png"
                        )),
                        mosaic
                    )

                    np.savez_compressed(
                        OUTPUT / (
                            f"32_lightweight_{name}.npz"
                        ),
                        left=left,
                        right=right,
                        disparity=disparity,
                        depth=stereo.depth_image(disparity),
                        labels=result.labels,
                        valid=result.valid,
                        unknown=result.unknown
                    )

                    print("Scene saved.", flush=True)

                if key in (ord("q"), 27):
                    break

            print(summarize(mode), flush=True)

except KeyboardInterrupt:

    print("\nInterrupted by user.")

finally:

    cv2.destroyAllWindows()

    report = (
        "========== LIGHTWEIGHT VALIDATION ==========\n"
        f"Calibration: {CALIBRATION.name}\n"
        "Disparities: 64\n"
        "Threads: 1\n"
        "WLS: Disabled\n"
        "Range: 1.20 - 20.00 m\n"
        + summarize("HEADLESS")
        + "\n"
        + summarize("VISUAL")
    )

    filename = OUTPUT / (
        f"32_lightweight_validation_{stamp}.txt"
    )

    filename.write_text(report)

    print(report)
    print("\nReport saved:", filename)
