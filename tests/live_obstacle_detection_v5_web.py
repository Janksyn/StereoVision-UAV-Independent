import sys
from pathlib import Path
from datetime import datetime
from time import perf_counter, process_time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.acquisition import StereoCapture
from stereo.rectification import StereoRectifier
from stereo.matching import StereoEstimator, MatchingSettings
from stereo.depth import DepthEstimator
from detection.obstacles_v5 import FragmentMergingDetector

cv2.setNumThreads(2)

calibration = ROOT / "calibration/stereo_20261223-204406.npz"

rectifier = StereoRectifier(calibration)
matcher = StereoEstimator(MatchingSettings())
estimator = DepthEstimator(rectifier.Q)

detector = FragmentMergingDetector(
    rectifier.P1,
    origin=(160, 100)
)

output = ROOT / "docs/validation"
output.mkdir(parents=True, exist_ok=True)

stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

window = "Stereo - Obstacle detection V5"

rng = np.random.default_rng(42)

palette = rng.integers(
    50, 256, (64001, 3),
    dtype=np.uint8
)

palette[0] = 0

history = []


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def disparity_color(disparity, reverse=False):

    values = disparity.astype(np.float32) / 16.0

    if reverse:
        values = -values

    valid = (values > 0) & (values <= 128)

    image = np.zeros(values.shape, dtype=np.uint8)

    image[valid] = np.clip(
        values[valid] * 255 / 128,
        0, 255
    ).astype(np.uint8)

    colored = cv2.applyColorMap(
        image, cv2.COLORMAP_JET
    )

    colored[~valid] = 0

    return colored


def depth_color(depth, valid):

    image = np.zeros(depth.shape, dtype=np.uint8)

    image[valid] = np.clip(
        255 * (1 - depth[valid] / 5.0),
        0, 255
    ).astype(np.uint8)

    colored = cv2.applyColorMap(
        image, cv2.COLORMAP_JET
    )

    colored[~valid] = 0

    return colored


def title(image, text):

    cv2.rectangle(
        image, (0, 0), (319, 23),
        (0, 0, 0), -1
    )

    cv2.putText(
        image, text, (5, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43, (255, 255, 255), 1
    )

    return image


import threading
import queue
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

display_queue = queue.Queue(maxsize=1)
frame_condition = threading.Condition()
latest_jpeg = None
frame_sequence = 0

def encode_jpeg_frames():
    global latest_jpeg, frame_sequence

    while True:
        image = display_queue.get()

        ok, jpeg = cv2.imencode(
            ".jpg", image,
            [cv2.IMWRITE_JPEG_QUALITY, 80]
        )

        if ok:
            with frame_condition:
                latest_jpeg = jpeg.tobytes()
                frame_sequence += 1
                frame_condition.notify_all()

class MJPEGStreamHandler(BaseHTTPRequestHandler):

    def do_GET(self):
        self.connection.settimeout(2)

        self.send_response(200)
        self.send_header(
            "Content-Type",
            "multipart/x-mixed-replace; boundary=frame"
        )
        self.end_headers()

        previous_sequence = -1

        try:
            while True:
                with frame_condition:
                    frame_condition.wait_for(
                        lambda: latest_jpeg is not None
                        and frame_sequence != previous_sequence
                    )

                    image = latest_jpeg
                    previous_sequence = frame_sequence

                self.wfile.write(
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(image)}\r\n\r\n".encode()
                    + image
                    + b"\r\n"
                )

        except OSError:
            pass

    def log_message(self, *args):
        pass

http = ThreadingHTTPServer(
    ("0.0.0.0", 8080), MJPEGStreamHandler
)

threading.Thread(
    target=encode_jpeg_frames, daemon=True
).start()

threading.Thread(
    target=http.serve_forever, daemon=True
).start()

print("Visualizador iniciado na porta 8080", flush=True)




print("Waiting for synchronization...", flush=True)

try:

    with StereoCapture() as capture:

        capture.read()

        wall_start = perf_counter()
        cpu_start = process_time()

        last_report = wall_start
        frame_count = 0

        while True:

            cycle_start = perf_counter()

            frame = capture.read()

            acquisition_end = perf_counter()

            left, right = rectifier.rectify(
                frame.left, frame.right
            )

            left = left[100:300, 160:480]
            right = right[100:300, 160:480]

            result = matcher.estimate(left, right)

            depth = estimator.estimate(
                result.refined
            )

            detection_start = perf_counter()

            detection = detector.detect(
                depth, result.confidence
            )

            detection_end = perf_counter()

            detection_ms = (
                detection_end - detection_start
            ) * 1000

            processing_ms = (
                detection_end - acquisition_end
            ) * 1000

            coverage = (
                100 * np.mean(detection.valid)
            )

            segmented = palette[detection.labels]

            # Gray: valid depth not assigned to an obstacle.
            # Black: unknown or out-of-range depth.

            unassigned = (
                detection.valid
                & (detection.labels == 0)
            )

            segmented[unassigned] = (70, 70, 70)

            annotated = gray(left)

            for obstacle in detection.obstacles:

                x1, y1, x2, y2 = obstacle.bbox

                color = tuple(
                    int(v)
                    for v in palette[obstacle.identifier]
                )

                cv2.rectangle(
                    annotated,
                    (x1, y1), (x2, y2),
                    color, 2
                )

                label = (
                    f"{obstacle.identifier}: "
                    f"{obstacle.distance:.2f}m"
                )

                cv2.putText(
                    annotated,
                    label,
                    (x1, max(35, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, color, 1
                )

            confidence_image = np.clip(
                result.confidence, 0, 255
            ).astype(np.uint8)

            panels = [
                title(gray(left), "LEFT"),
                title(gray(right), "RIGHT"),
                title(
                    disparity_color(result.left),
                    "RAW DISPARITY"
                ),
                title(
                    disparity_color(
                        result.right, reverse=True
                    ),
                    "RIGHT DISPARITY"
                ),
                title(
                    disparity_color(result.refined),
                    "WLS DISPARITY"
                ),
                title(
                    gray(confidence_image),
                    "CONFIDENCE"
                ),
                title(
                    depth_color(depth, detection.valid),
                    "METRIC DEPTH"
                ),
                title(
                    segmented,
                    "DEPTH SEGMENTATION"
                ),
                title(
                    annotated,
                    "DETECTED OBSTACLES"
                )
            ]

            mosaic = np.vstack([
                np.hstack(panels[0:3]),
                np.hstack(panels[3:6]),
                np.hstack(panels[6:9])
            ])

            frame_count += 1

            elapsed = perf_counter() - wall_start

            fps = frame_count / elapsed

            cpu = (
                100 * (process_time() - cpu_start)
                / elapsed
            )

            footer = np.zeros(
                (70, mosaic.shape[1], 3),
                dtype=np.uint8
            )

            message = (
                f"FPS: {fps:.2f} | "
                f"CPU: {cpu:.1f}% | "
                f"Valid: {coverage:.1f}% | "
                f"Obstacles: {len(detection.obstacles)}"
            )

            cv2.putText(
                footer, message, (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 0), 1
            )

            message2 = (
                f"Processing: {processing_ms:.2f} ms | "
                f"Detection: {detection_ms:.2f} ms | "
                "HTTP/MJPEG"
            )

            cv2.putText(
                footer, message2, (10, 53),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1
            )

            display = np.vstack((mosaic, footer))

            try:
                display_queue.put_nowait(display)
            except queue.Full:
                try:
                    display_queue.get_nowait()
                except queue.Empty:
                    pass

                try:
                    display_queue.put_nowait(display)
                except queue.Full:
                    pass

            cycle_ms = (
                perf_counter() - cycle_start
            ) * 1000

            history.append((
                processing_ms,
                detection_ms,
                cycle_ms,
                coverage,
                len(detection.obstacles)
            ))

            if perf_counter() - last_report >= 2:

                print(
                    f"FPS={fps:.2f} | "
                    f"CPU={cpu:.1f}% | "
                    f"Detection={detection_ms:.2f} ms | "
                    f"Coverage={coverage:.1f}% | "
                    f"Obstacles={len(detection.obstacles)}",
                    flush=True
                )

                for obstacle in detection.obstacles:

                    x, y, z = obstacle.position

                    print(
                        f"  ID={obstacle.identifier} | "
                        f"Distance={obstacle.distance:.3f} m | "
                        f"XYZ=({x:.3f},{y:.3f},{z:.3f}) m | "
                        f"Size={obstacle.width:.3f} x "
                        f"{obstacle.height:.3f} m | "
                        f"Area={obstacle.area} px"
                    )

                last_report = perf_counter()


except KeyboardInterrupt:
    pass

finally:

    http.shutdown()
    http.server_close()

    if history:

        data = np.asarray(history)

        lines = [
            "========== LIVE DETECTION VALIDATION ==========",
            f"Calibration: {calibration.name}",
            f"Frames: {len(data)}",
            f"FPS: {fps:.3f}",
            f"CPU (one-core equivalent): {cpu:.2f}%",
            f"Processing mean: {data[:,0].mean():.3f} ms",
            f"Processing P95: {np.percentile(data[:,0],95):.3f} ms",
            f"Detection mean: {data[:,1].mean():.3f} ms",
            f"Detection P95: {np.percentile(data[:,1],95):.3f} ms",
            f"Cycle mean: {data[:,2].mean():.3f} ms",
            f"Cycle P95: {np.percentile(data[:,2],95):.3f} ms",
            f"Coverage mean: {data[:,3].mean():.2f}%",
            f"Obstacles mean: {data[:,4].mean():.2f}"
        ]

        report = output / f"27_live_detection_v5_web_{stamp}.txt"

        report.write_text(
            "\n".join(lines) + "\n"
        )

        print("\n".join(lines))
        print("Report:", report)
