import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.acquisition import StereoCapture

cv2.setNumThreads(2)

p = np.load(ROOT / "calibration/calibracao_stereo_185mm.npz")

K1, K2 = p["K1"], p["K2"]
D1, D2 = p["D1"], p["D2"]

pattern = (9, 6)

obj = np.zeros((54, 3), np.float32)
obj[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)
obj *= 0.025

def detect(img):
    found, pts = cv2.findChessboardCornersSB(img, pattern)

    if not found:
        return None

    if pts[0, 0, 0] > pts[-1, 0, 0]:
        pts = pts[::-1].copy()

    return pts

def angles(R):
    return np.array(cv2.RQDecomp3x3(R)[0])

def evaluate(name, left, right, R1, R2, P1, P2):
    a = cv2.undistortPoints(
        left, K1, D1, R=R1, P=P1
    ).reshape(-1, 2)

    b = cv2.undistortPoints(
        right, K2, D2, R=R2, P=P2
    ).reshape(-1, 2)

    dy = a[:, 1] - b[:, 1]
    x = a[:, 0] - a[:, 0].mean()
    y = a[:, 1] - a[:, 1].mean()

    A = np.column_stack((np.ones(len(x)), x, y))
    coef = np.linalg.lstsq(A, dy, rcond=None)[0]

    residual = dy - A @ coef

    print(f"\n=== {name} ===")
    print(f"Signed mean: {dy.mean():.4f} px")
    print(f"Absolute median: {np.median(abs(dy)):.4f} px")
    print(f"P95: {np.percentile(abs(dy), 95):.4f} px")
    print(f"Offset: {coef[0]:.6f} px")
    print(f"Horizontal slope: {coef[1]:.6f} px/px")
    print(f"Vertical slope: {coef[2]:.6f} px/px")
    print(f"Nonlinear residual RMS: "
          f"{np.sqrt(np.mean(residual**2)):.6f} px")

with StereoCapture() as capture:
    capture.read()

    while True:
        frame = capture.read()

        left = detect(frame.left)
        right = detect(frame.right)

        view = np.hstack((frame.left, frame.right))
        view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)

        ready = left is not None and right is not None

        cv2.putText(
            view,
            "READY - PRESS S" if ready else "BOARD NOT DETECTED",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0,255,0) if ready else (0,0,255),
            2
        )

        cv2.imshow("Geometry test", view)
        key = cv2.waitKey(1) & 0xff

        if key in (ord("q"), 27):
            sys.exit(0)

        if key in (ord("s"), ord("S")) and ready:
            break

cv2.destroyAllWindows()

ok1, rv1, tv1 = cv2.solvePnP(obj, left, K1, D1)
ok2, rv2, tv2 = cv2.solvePnP(obj, right, K2, D2)

if not (ok1 and ok2):
    raise RuntimeError("Pose estimation failed")

RL = cv2.Rodrigues(rv1)[0]
RR = cv2.Rodrigues(rv2)[0]

Rnew = RR @ RL.T
Tnew = tv2 - Rnew @ tv1

print("\n=== INDIVIDUAL REPROJECTION ===")

for name, pts, K, D, rv, tv in (
    ("LEFT", left, K1, D1, rv1, tv1),
    ("RIGHT", right, K2, D2, rv2, tv2)
):
    projected = cv2.projectPoints(obj, rv, tv, K, D)[0]
    error = projected.reshape(-1,2) - pts.reshape(-1,2)
    rms = np.sqrt(np.mean(np.sum(error**2, axis=1)))
    print(f"{name}: RMS={rms:.6f} px")

print("\n=== RELATIVE ROTATION (degrees) ===")
print("Stored:", angles(p["R"]))
print("Current:", angles(Rnew))
print("Difference:", angles(Rnew @ p["R"].T))

print("\n=== TRANSLATION (mm) ===")
print("Stored:", p["T"].ravel() * 1000)
print("Current:", Tnew.ravel() * 1000)

evaluate(
    "STORED RECTIFICATION",
    left, right,
    p["R1"], p["R2"], p["P1"], p["P2"]
)

R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
    K1, D1, K2, D2,
    (640, 400),
    Rnew, Tnew,
    flags=cv2.CALIB_ZERO_DISPARITY,
    alpha=0
)

evaluate(
    "CURRENT POSE RECTIFICATION",
    left, right, R1, R2, P1, P2
)
