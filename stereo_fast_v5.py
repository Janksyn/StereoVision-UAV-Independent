import cv2
import numpy as np
import threading
import queue
import argparse

from pathlib import Path
from time import perf_counter, process_time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from stereo.acquisition import StereoCapture

# Configuration
cv2.setNumThreads(2)

ROOT = Path(__file__).resolve().parent
CALIBRATION = ROOT / "calibration/stereo_20261223-204406.npz"

X, Y = 160, 100
WIDTH, HEIGHT = 320, 200

MIN_DISTANCE = 0.60
MAX_DISTANCE = 20.0
NUM_DISPARITIES = 128

NUM_SECTORS = 16
MIN_SUPPORT = 12

DISPLAY_FPS = 5
JPEG_QUALITY = 80
PORT = 8080

parser = argparse.ArgumentParser()
parser.add_argument("--no-display", action="store_true")
args = parser.parse_args()

DISPLAY_ENABLED = not args.no_display

clients_lock = threading.Lock()
active_clients = 0

visual_queue = queue.Queue(maxsize=1)

# Calibrated fixed-point rectification maps
with np.load(CALIBRATION) as calibration:

    Q = calibration["Q"].copy()
    P1 = calibration["P1"].copy()

    roi = np.s_[Y:Y+HEIGHT, X:X+WIDTH]

    left_maps = cv2.convertMaps(
        calibration["mapLx"][roi],
        calibration["mapLy"][roi],
        cv2.CV_16SC2
    )

    right_maps = cv2.convertMaps(
        calibration["mapRx"][roi],
        calibration["mapRy"][roi],
        cv2.CV_16SC2
    )

# Single-pass stereo matching
matcher = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=NUM_DISPARITIES,
    blockSize=1,
    P1=8,
    P2=32,
    disp12MaxDiff=1,
    preFilterCap=31,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=2,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

right_matcher = cv2.ximgproc.createRightMatcher(matcher)

wls = cv2.ximgproc.createDisparityWLSFilter(matcher)
wls.setLambda(8000.0)
wls.setSigmaColor(1.5)

# Direct conversion using calibrated Q
numerator = float(Q[2, 3])
coefficient = float(Q[3, 2]) / 16.0
offset = float(Q[3, 3])

# Fixed-point disparity limits
d_near = (numerator / MIN_DISTANCE - offset) / coefficient
d_far = (numerator / MAX_DISTANCE - offset) / coefficient

D_MIN = max(1, int(np.ceil(min(d_near, d_far))))
D_MAX = min(
    NUM_DISPARITIES * 16 - 1,
    int(np.floor(max(d_near, d_far)))
)

fx = float(P1[0, 0])
cx = float(P1[0, 2]) - X

edges = np.linspace(
    0, WIDTH, NUM_SECTORS + 1, dtype=np.int32
)

angles = np.degrees(
    np.arctan(
        ((edges[:-1] + edges[1:]) / 2 - cx) / fx
    )
)

# Local spatial support


def detect(disparity):

    valid = (
        (disparity >= D_MIN)
        & (disparity <= D_MAX)
    )

    # Reject isolated disparity samples
    support = cv2.boxFilter(
        valid.astype(np.uint8),
        cv2.CV_8U,
        (3, 3),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT
    )

    reliable = valid & (support >= 6)

    distances = np.full(
        NUM_SECTORS, np.nan, dtype=np.float32
    )

    nearest_disparities = np.zeros(
        NUM_SECTORS, dtype=np.int16
    )

    for i in range(NUM_SECTORS):

        a, b = edges[i], edges[i+1]

        region = disparity[:, a:b]
        mask = reliable[:, a:b]

        values = region[mask]

        if values.size < MIN_SUPPORT:
            continue

        # Disparity bins of one pixel.
        # Search from nearest to farthest.
        bins = np.bincount(
            values.astype(np.int32) // 16,
            minlength=NUM_DISPARITIES
        )

        supported = bins.copy()
        supported[1:] += bins[:-1]

        candidates = np.flatnonzero(
            supported >= MIN_SUPPORT
        )

        if candidates.size == 0:
            continue

        nearest_bin = int(candidates[-1])

        selected = values[
            (values >= max(0, nearest_bin-1)*16)
            & (values < (nearest_bin+1)*16)
        ]

        if selected.size == 0:
            continue

        d = float(np.mean(selected))

        denominator = d * coefficient + offset

        if denominator <= 0:
            continue

        distance = numerator / denominator

        if MIN_DISTANCE <= distance <= MAX_DISTANCE:

            distances[i] = distance
            nearest_disparities[i] = int(d)

    return distances, nearest_disparities, reliable


# Lightweight asynchronous MJPEG server
display_queue = queue.Queue(maxsize=1)

frame_condition = threading.Condition()

latest_jpeg = None
frame_sequence = 0


def jpeg_worker():

    global latest_jpeg, frame_sequence

    while True:

        image = display_queue.get()

        ok, encoded = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )

        if ok:

            with frame_condition:

                latest_jpeg = encoded.tobytes()
                frame_sequence += 1
                frame_condition.notify_all()


class StreamHandler(BaseHTTPRequestHandler):

    def do_GET(self):

        global active_clients

        with clients_lock:
            active_clients += 1

        try:
            self.stream()
        finally:
            with clients_lock:
                active_clients -= 1

    def stream(self):

        self.connection.settimeout(2)

        self.send_response(200)

        self.send_header(
            "Content-Type",
            "multipart/x-mixed-replace; boundary=frame"
        )

        self.end_headers()

        previous = -1

        try:

            while True:

                with frame_condition:

                    ready = frame_condition.wait_for(
                        lambda:
                        latest_jpeg is not None
                        and frame_sequence != previous,
                        timeout=2.0
                    )

                    if not ready:
                        return

                    image = latest_jpeg
                    previous = frame_sequence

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


def publish(image):

    try:
        display_queue.put_nowait(image)

    except queue.Full:

        try:
            display_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            display_queue.put_nowait(image)
        except queue.Full:
            pass


def title(image, text):

    cv2.rectangle(
        image, (0, 0), (WIDTH-1, 22),
        (0, 0, 0), -1
    )

    cv2.putText(
        image, text, (5, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43, (255, 255, 255), 1
    )

    return image


def visualize(
    left, disparity, reliable,
    distances, nearest_disparities,
    fps, cpu, processing_ms
):

    original = cv2.cvtColor(
        left, cv2.COLOR_GRAY2BGR
    )

    # Disparity visualization only
    scaled = np.clip(
        disparity.astype(np.float32)
        * (255.0 / (NUM_DISPARITIES * 16)),
        0, 255
    ).astype(np.uint8)

    colored = cv2.applyColorMap(
        scaled, cv2.COLORMAP_JET
    )

    colored[~reliable] = 0


    denominator = (
        disparity.astype(np.float32) * coefficient + offset
    )

    depth = np.full(
        disparity.shape, np.nan, dtype=np.float32
    )

    np.divide(
        numerator, denominator,
        out=depth,
        where=reliable & (denominator > 0)
    )

    overlay = original.copy()

    near = reliable & (depth < 3.0)
    middle = reliable & (depth >= 3.0) & (depth < 5.0)
    far = reliable & (depth >= 5.0)

    overlay[near] = (0, 0, 255)
    overlay[middle] = (0, 165, 255)
    overlay[far] = (0, 255, 0)

    obstacles = cv2.addWeighted(
        original, 0.55, overlay, 0.45, 0
    )

    for i, distance in enumerate(distances):

        if not np.isfinite(distance):
            continue

        a = int(edges[i])

        cv2.putText(
            obstacles,
            f"{distance:.1f}",
            (a, HEIGHT-8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.30, (255, 255, 255), 1
        )

    mosaic = np.hstack([
        title(original, "LEFT"),
        title(colored, "DISPARITY"),
        title(obstacles, "OBSTACLE REGIONS")
    ])

    footer = np.zeros(
        (50, mosaic.shape[1], 3),
        dtype=np.uint8
    )

    known = distances[np.isfinite(distances)]

    nearest = (
        f"{known.min():.2f} m"
        if known.size else "UNKNOWN"
    )

    cv2.putText(
        footer,
        f"FPS: {fps:.2f} | CPU: {cpu:.1f}% | "
        f"Processing: {processing_ms:.2f} ms",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48, (0, 255, 0), 1
    )

    cv2.putText(
        footer,
        f"Nearest: {nearest} | "
        f"Occupied sectors: {known.size}/{NUM_SECTORS}",
        (8, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48, (255, 255, 255), 1
    )

    publish(np.vstack([mosaic, footer]))


def visualization_worker():

    while True:

        data = visual_queue.get()
        visualize(*data)


def submit_visualization(data):

    try:
        visual_queue.put_nowait(data)

    except queue.Full:

        try:
            visual_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            visual_queue.put_nowait(data)
        except queue.Full:
            pass


# Main application
http = None

if DISPLAY_ENABLED:

    http = ThreadingHTTPServer(
        ("0.0.0.0", PORT), StreamHandler
    )

    http.daemon_threads = True

    threading.Thread(
        target=jpeg_worker, daemon=True
    ).start()

    threading.Thread(
        target=visualization_worker, daemon=True
    ).start()

    threading.Thread(
        target=http.serve_forever, daemon=True
    ).start()

print("Stereo Fast V5 started", flush=True)
print("Calibration:", CALIBRATION.name)
print("Disparities:", NUM_DISPARITIES)
print("Distance range:", MIN_DISTANCE, MAX_DISTANCE)
print("Visualization FPS:", DISPLAY_FPS)
print("HTTP port:", PORT)
print("Waiting for synchronization...", flush=True)

fps = 0.0
cpu = 0.0

try:

    with StereoCapture() as capture:

        capture.read()

        report_start = perf_counter()
        cpu_start = process_time()

        last_display = 0.0

        acquisition_sum = 0.0
        rectification_sum = 0.0
        left_sum = 0.0
        right_sum = 0.0
        wls_sum = 0.0

        frames = 0
        matching_sum = 0.0
        detection_sum = 0.0
        processing_sum = 0.0

        while True:

            acquisition_start = perf_counter()

            frame = capture.read()

            t0 = perf_counter()

            acquisition_sum += (
                t0 - acquisition_start
            ) * 1000

            left = cv2.remap(
                frame.left, *left_maps,
                cv2.INTER_LINEAR
            )

            right = cv2.remap(
                frame.right, *right_maps,
                cv2.INTER_LINEAR
            )

            t1 = perf_counter()

            disparity_left = matcher.compute(left, right)

            t_left = perf_counter()

            disparity_right = right_matcher.compute(right, left)

            t_right = perf_counter()

            disparity = wls.filter(
                disparity_left, left, None, disparity_right
            )

            t2 = perf_counter()

            rectification_sum += (t1-t0)*1000
            left_sum += (t_left-t1)*1000
            right_sum += (t_right-t_left)*1000
            wls_sum += (t2-t_right)*1000

            distances, nearest_disparities, reliable = detect(
                disparity
            )

            t3 = perf_counter()

            matching_ms = (t2-t1)*1000
            detection_ms = (t3-t2)*1000
            processing_ms = (t3-t0)*1000

            frames += 1

            matching_sum += matching_ms
            detection_sum += detection_ms
            processing_sum += processing_ms

            now = perf_counter()

            if DISPLAY_ENABLED:

                with clients_lock:
                    has_clients = active_clients > 0

                if has_clients and now-last_display >= 1.0/DISPLAY_FPS:

                    submit_visualization((
                        left, disparity, reliable,
                        distances, nearest_disparities,
                        fps, cpu, processing_ms
                    ))

                    last_display = now

            elapsed = now-report_start

            if elapsed >= 2.0:

                fps = frames/elapsed

                cpu = (
                    100*(process_time()-cpu_start)
                    / elapsed
                )

                known = distances[np.isfinite(distances)]

                nearest = (
                    f"{known.min():.2f} m"
                    if known.size else "UNKNOWN"
                )

                print("", end="")
                print("=" * 58)
                print("          OBSTACULOS DETECTADOS")
                print("=" * 58)
                print(f"{'SETOR':<16}{'ANGULO':>12}{'DISTANCIA':>18}")
                print("-" * 58)

                for angle, distance in zip(angles, distances):

                    if not np.isfinite(distance):
                        continue

                    if angle < -5:
                        side = "ESQUERDA"
                    elif angle > 5:
                        side = "DIREITA"
                    else:
                        side = "CENTRO"

                    if distance < 3.0:
                        color = ""
                    elif distance < 5.0:
                        color = ""
                    else:
                        color = ""

                    print(
                        f"{color}"
                        f"{side:<16}"
                        f"{angle:>+11.1f}°"
                        f"{distance:>15.2f} m"
                        f""
                    )

                print("-" * 58)

                if known.size:
                    print(f"OBSTACULO MAIS PROXIMO: {known.min():.2f} m")
                else:
                    print("NENHUMA DISTANCIA VALIDA")

                print(f"SETORES DETECTADOS: {known.size}/{NUM_SECTORS}")
                print("=" * 58, flush=True)

                frames = 0
                matching_sum = 0.0
                detection_sum = 0.0
                processing_sum = 0.0

                report_start = perf_counter()
                cpu_start = process_time()

except KeyboardInterrupt:
    pass

finally:

    if http is not None:
        http.shutdown()
        http.server_close()

    print("Stereo Fast stopped.")
