import sys
import time
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.acquisition import StereoCapture

cv2.setNumThreads(2)

PATTERN = (9, 6)
TARGET = 100

CAPTURE_INTERVAL = 1.0
STABILITY_TIME = 0.7
STABILITY_LIMIT = 1.0
MIN_POSE_CHANGE = 5.0

stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

folder = ROOT / "calibration" / f"auto_capture_{stamp}"
folder.mkdir(parents=True, exist_ok=False)

accepted = []
previous = None
stable_since = None
last_capture = 0
count = 0


def detect(img):
    found, corners = cv2.findChessboardCornersSB(
        img,
        PATTERN,
        flags=cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if not found:
        return None

    if corners[0, 0, 0] > corners[-1, 0, 0]:
        corners = corners[::-1].copy()

    return corners


def distance(a, b):
    return np.sqrt(
        np.mean(np.sum((a - b)**2, axis=-1))
    )


def preview(img, corners, label):
    view = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if corners is not None:
        cv2.drawChessboardCorners(
            view, PATTERN, corners, True
        )

    cv2.putText(
        view, label, (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 255, 255), 2
    )

    return view


cv2.namedWindow(
    "Automatic calibration capture",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "Automatic calibration capture",
    1280, 480
)

print("\nAUTOMATIC CAPTURE")
print(f"Target: {TARGET} pairs")
print(f"Directory: {folder}")
print("Move the board and hold each position.")
print("Q: finish capture")
print("Starting in 5 seconds...", flush=True)

time.sleep(5)

with StereoCapture() as capture:

    capture.read()

    while count < TARGET:

        frame = capture.read()

        left = frame.left
        right = frame.right

        cornersL = detect(left)
        cornersR = detect(right)

        now = time.monotonic()

        ready = (
            cornersL is not None
            and cornersR is not None
        )

        status = "BOARD NOT DETECTED"
        color = (0, 0, 255)

        if ready:

            current = np.vstack((
                cornersL.reshape(-1, 2),
                cornersR.reshape(-1, 2)
            ))

            if previous is None:
                stable_since = now

            elif distance(current, previous) > STABILITY_LIMIT:
                stable_since = now

            previous = current.copy()

            stable = (
                stable_since is not None
                and now - stable_since >= STABILITY_TIME
            )

            novel = all(
                distance(current, old) >= MIN_POSE_CHANGE
                for old in accepted
            )

            if not stable:
                status = "HOLD STILL"
                color = (0, 255, 255)

            elif not novel:
                status = "MOVE BOARD - SIMILAR POSE"
                color = (0, 255, 255)

            else:
                status = "READY"
                color = (0, 255, 0)

                if now - last_capture >= CAPTURE_INTERVAL:

                    index = count + 1

                    pathL = folder / f"left_{index:03d}.png"
                    pathR = folder / f"right_{index:03d}.png"

                    savedL = cv2.imwrite(str(pathL), left)
                    savedR = cv2.imwrite(str(pathR), right)

                    if not (savedL and savedR):
                        pathL.unlink(missing_ok=True)
                        pathR.unlink(missing_ok=True)
                        raise RuntimeError("Image save failed")

                    np.savez(
                        folder / f"corners_{index:03d}.npz",
                        left=cornersL,
                        right=cornersR
                    )

                    accepted.append(current.copy())

                    count += 1
                    last_capture = now

                    status = f"SAVED PAIR {count}"
                    color = (0, 255, 0)

                    print(
                        f"Saved pair {count}/{TARGET}",
                        flush=True
                    )

        else:
            previous = None
            stable_since = None

        mosaic = np.hstack((
            preview(left, cornersL, "LEFT"),
            preview(right, cornersR, "RIGHT")
        ))

        footer = np.zeros(
            (80, mosaic.shape[1], 3),
            dtype=np.uint8
        )

        cv2.putText(
            footer,
            f"Captured: {count}/{TARGET} | {status}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, color, 2
        )

        cv2.putText(
            footer,
            "AUTOMATIC CAPTURE | Q: finish",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 1
        )

        cv2.imshow(
            "Automatic calibration capture",
            np.vstack((mosaic, footer))
        )

        key = cv2.waitKey(1) & 0xff

        if key in (ord("q"), ord("Q"), 27):
            break

cv2.destroyAllWindows()

print("\n========== CAPTURE COMPLETE ==========")
print(f"Saved pairs: {count}")
print(f"Saved images: {count * 2}")
print(f"Directory: {folder}")
print("Previous calibration was NOT modified.")
