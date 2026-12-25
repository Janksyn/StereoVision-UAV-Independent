import sys
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.acquisition import StereoCapture
from stereo.rectification import StereoRectifier

cv2.setNumThreads(2)

rectifier = StereoRectifier(
    ROOT / "calibration/stereo_20261223-204406.npz"
)

output = ROOT / "docs/validation"
output.mkdir(parents=True, exist_ok=True)

pattern = (9, 6)
target = 10

before = []
after = []
disparities = []

accepted = 0
measuring = False
completed = False

window = "Chessboard validation"

cv2.namedWindow(window, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window, 1100, 740)

print("S: Start measurement")
print("Q: Quit")
print("Wait for all four green indicators.", flush=True)

with StereoCapture() as capture:

    capture.read()

    while True:

        frame = capture.read()

        left_rect, right_rect = rectifier.rectify(
            frame.left, frame.right
        )

        panels = []
        corners_list = []

        for name, image in (
            ("LEFT RAW", frame.left),
            ("RIGHT RAW", frame.right),
            ("LEFT RECTIFIED", left_rect),
            ("RIGHT RECTIFIED", right_rect),
        ):

            found, corners = cv2.findChessboardCornersSB(
                image, pattern
            )

            panel = cv2.cvtColor(
                image, cv2.COLOR_GRAY2BGR
            )

            if found:

                points = corners.reshape(-1, 2)

                if points[0, 0] > points[-1, 0]:
                    points = points[::-1]

                corners_list.append(points.copy())

                cv2.drawChessboardCorners(
                    panel, pattern, corners, True
                )

            else:
                corners_list.append(None)

            color = (
                (0, 255, 0) if found
                else (0, 0, 255)
            )

            status = (
                "DETECTED" if found
                else "NOT DETECTED"
            )

            cv2.putText(
                panel,
                f"{name}: {status}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, color, 2
            )

            panels.append(panel)

        valid = all(
            points is not None
            for points in corners_list
        )

        mosaic = np.vstack((
            np.hstack(panels[:2]),
            np.hstack(panels[2:])
        ))

        if valid and not measuring and not completed:
            measuring = True

        if measuring and valid:

            raw_l, raw_r, rect_l, rect_r = corners_list

            before.extend(
                np.abs(raw_l[:, 1] - raw_r[:, 1])
            )

            after.extend(
                np.abs(rect_l[:, 1] - rect_r[:, 1])
            )

            disparities.extend(
                rect_l[:, 0] - rect_r[:, 0]
            )

            accepted += 1

            print(
                f"Valid pairs: {accepted}/{target}",
                flush=True
            )

            if accepted >= target:

                measuring = False
                completed = True

                b = np.asarray(before)
                a = np.asarray(after)
                d = np.asarray(disparities)

                lines = [
                    "========== CHESSBOARD VALIDATION ==========",
                    f"Accepted pairs: {accepted}",
                    f"Evaluated corners: {len(a)}",
                    "",
                    f"{'Metric':<24}{'Before':>12}{'After':>12}"
                ]

                for name, function in (
                    ("Mean (px)", np.mean),
                    ("Median (px)", np.median),
                    ("RMS (px)", lambda x: np.sqrt(np.mean(x*x))),
                    ("P95 (px)", lambda x: np.percentile(x, 95)),
                    ("Maximum (px)", np.max),
                ):

                    lines.append(
                        f"{name:<24}"
                        f"{function(b):>12.4f}"
                        f"{function(a):>12.4f}"
                    )

                lines.append("")
                lines.append("Residual vertical error:")

                for threshold in (0.5, 1.0, 2.0, 3.0):

                    lines.append(
                        f"Within {threshold:.1f} px: "
                        f"{100*np.mean(a <= threshold):.2f}%"
                    )

                lines.append(
                    f"Positive disparities: "
                    f"{100*np.mean(d > 0):.2f}%"
                )

                lines.append(
                    f"Median disparity: {np.median(d):.3f} px"
                )

                report = "\n".join(lines)

                stamp = datetime.now().strftime(
                    "%Y%m%d-%H%M%S"
                )

                report_path = output / (
                    f"06_chessboard_{stamp}.txt"
                )

                image_path = output / (
                    f"06_chessboard_{stamp}.png"
                )

                report_path.write_text(
                    report + "\n",
                    encoding="utf-8"
                )

                if not cv2.imwrite(str(image_path), mosaic):
                    raise RuntimeError("Image saving failed")

                print("\n" + report)
                print("\nMEASUREMENT COMPLETE")
                print("Report:", report_path)
                print("Image:", image_path)
                print("Press Q to quit.", flush=True)

        if completed:

            message = "COMPLETE - RESULTS SAVED - PRESS Q"
            color = (0, 255, 0)

        elif measuring:

            if valid:
                message = f"MEASURING: {accepted}/{target}"
                color = (0, 255, 255)
            else:
                message = (
                    f"WAITING FOR BOARD: {accepted}/{target}"
                )
                color = (0, 0, 255)

        elif valid:

            message = "AUTOMATIC CAPTURE"
            color = (0, 255, 0)

        else:

            message = "POSITION CHESSBOARD IN BOTH CAMERAS"
            color = (0, 0, 255)

        footer = np.zeros((60, mosaic.shape[1], 3),
                          dtype=np.uint8)

        cv2.putText(
            footer, message,
            (15, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9, color, 2
        )

        display = np.vstack((mosaic, footer))

        cv2.imshow(window, display)

        key = cv2.waitKey(1) & 0xFF

        if key in (27, ord("q"), ord("Q")):
            break

        if key in (ord("s"), ord("S")):

            if valid and not measuring and not completed:

                measuring = True

                print(
                    "Measurement started. Keep the board still.",
                    flush=True
                )

cv2.destroyAllWindows()
