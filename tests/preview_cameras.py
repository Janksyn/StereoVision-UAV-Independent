import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.acquisition import StereoCapture

window = "Stereo camera preview"

cv2.namedWindow(window, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window, 1280, 400)

with StereoCapture() as capture:

    while True:

        frame = capture.read()

        left = frame.left.copy()
        right = frame.right.copy()

        cv2.putText(
            left, "LEFT", (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2
        )

        cv2.putText(
            right, "RIGHT", (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2
        )

        mosaic = np.hstack((left, right))

        cv2.imshow(window, mosaic)

        key = cv2.waitKey(1) & 0xFF

        if key in (27, ord("q"), ord("Q")):
            break

cv2.destroyAllWindows()
