import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereo.acquisition import StereoCapture

cv2.setNumThreads(2)
pattern = (9, 6)

def inspect(img, name):
    view = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    found, corners = cv2.findChessboardCornersSB(img, pattern)

    if found:
        x, y, w, h = cv2.boundingRect(corners)
        roi = img[y:y+h, x:x+w]

        sharpness = cv2.Laplacian(
            roi, cv2.CV_64F
        ).var()

        cv2.rectangle(
            view, (x, y), (x+w, y+h),
            (0, 255, 0), 1
        )

        cv2.putText(
            view, f"Focus: {sharpness:.2f}",
            (10, 55), cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

        zoom = cv2.resize(
            roi, (480, 320),
            interpolation=cv2.INTER_NEAREST
        )
    else:
        zoom = np.zeros((320, 480), dtype=np.uint8)

        cv2.putText(
            view, "BOARD NOT DETECTED",
            (10, 55), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 0, 255), 2
        )

    cv2.putText(
        view, name, (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 255, 255), 2
    )

    view = cv2.resize(view, (480, 300))
    zoom = cv2.cvtColor(zoom, cv2.COLOR_GRAY2BGR)

    return np.vstack((view, zoom))

cv2.namedWindow("Focus inspection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Focus inspection", 960, 620)

with StereoCapture() as capture:
    capture.read()

    while True:
        frame = capture.read()

        left = inspect(frame.left, "LEFT RAW")
        right = inspect(frame.right, "RIGHT RAW")

        cv2.imshow(
            "Focus inspection",
            np.hstack((left, right))
        )

        key = cv2.waitKey(1) & 0xff

        if key in (ord("q"), ord("Q"), 27):
            break

cv2.destroyAllWindows()
