from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

cv2.setNumThreads(2)

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT / "calibration/auto_capture_20261223-202029"

old_file = ROOT / "calibration/calibracao_stereo_185mm.npz"

stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
output = ROOT / "calibration" / f"stereo_{stamp}.npz"

SIZE = (640, 400)
PATTERN = (9, 6)
SQUARE = 0.025

obj = np.zeros((54, 3), np.float32)
obj[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)
obj *= SQUARE

paths = sorted(folder.glob("corners_*.npz"))

left = []
right = []
ids = []

for path in paths:
    with np.load(path) as p:
        left.append(p["left"].astype(np.float32))
        right.append(p["right"].astype(np.float32))
        ids.append(path.stem.split("_")[-1])

if len(paths) < 40:
    raise RuntimeError("Insufficient calibration pairs")

# Reserve 15 observations distributed across acquisition.
validation = np.linspace(
    0, len(paths)-1, 15, dtype=int
)

training = [
    i for i in range(len(paths))
    if i not in validation
]

objects = [obj.copy() for i in training]
pointsL = [left[i] for i in training]
pointsR = [right[i] for i in training]

print("\n=== DATASET ===", flush=True)
print("Total:", len(paths))
print("Calibration:", len(training))
print("Validation:", len(validation))
print("Validation IDs:", [ids[i] for i in validation])

print("\nCalibrating LEFT camera...", flush=True)

rmsL, K1, D1, _, _ = cv2.calibrateCamera(
    objects, pointsL, SIZE, None, None
)

print("Left RMS:", rmsL, flush=True)

print("\nCalibrating RIGHT camera...", flush=True)

rmsR, K2, D2, _, _ = cv2.calibrateCamera(
    objects, pointsR, SIZE, None, None
)

print("Right RMS:", rmsR, flush=True)

print("\nCalibrating stereo geometry...", flush=True)

criteria = (
    cv2.TERM_CRITERIA_EPS |
    cv2.TERM_CRITERIA_MAX_ITER,
    100, 1e-7
)

rmsStereo, K1, D1, K2, D2, R, T, E, F = (
    cv2.stereoCalibrate(
        objects, pointsL, pointsR,
        K1, D1, K2, D2, SIZE,
        criteria=criteria,
        flags=cv2.CALIB_USE_INTRINSIC_GUESS
    )
)

R1, R2, P1, P2, Q, roi1, roi2 = (
    cv2.stereoRectify(
        K1, D1, K2, D2,
        SIZE, R, T,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0
    )
)

mapLx, mapLy = cv2.initUndistortRectifyMap(
    K1, D1, R1, P1, SIZE, cv2.CV_32FC1
)

mapRx, mapRy = cv2.initUndistortRectifyMap(
    K2, D2, R2, P2, SIZE, cv2.CV_32FC1
)

new = dict(
    K1=K1, D1=D1,
    K2=K2, D2=D2,
    R=R, T=T, E=E, F=F,
    R1=R1, R2=R2,
    P1=P1, P2=P2, Q=Q,
    roi1=roi1, roi2=roi2,
    mapLx=mapLx, mapLy=mapLy,
    mapRx=mapRx, mapRy=mapRy,
    image_size=np.array(SIZE),
    square_size=SQUARE,
    rmsL=rmsL,
    rmsR=rmsR,
    rmsStereo=rmsStereo,
    baseline=np.linalg.norm(T),
    training_ids=np.array([ids[i] for i in training]),
    validation_ids=np.array([ids[i] for i in validation])
)

np.savez(output, **new)

print("\n========== CALIBRATION RESULTS ==========")

print(f"Left RMS:   {rmsL:.6f} px")
print(f"Right RMS:  {rmsR:.6f} px")
print(f"Stereo RMS: {rmsStereo:.6f} px")

for name in ("K1", "K2", "D1", "D2", "R"):
    print(f"\n{name}:\n{new[name]}")

print("\nRotation (degrees):")
print(cv2.RQDecomp3x3(R)[0])

print("\nTranslation (mm):")
print(T.ravel() * 1000)

print(f"\nBaseline: {np.linalg.norm(T)*1000:.4f} mm")
print(f"Rectified focal length: {P1[0,0]:.4f} px")


def evaluate(label, p, indices):

    errors = []
    signed = []
    disparities = []

    print(f"\n=== {label} ===")

    for i in indices:

        a = cv2.undistortPoints(
            left[i], p["K1"], p["D1"],
            R=p["R1"], P=p["P1"]
        ).reshape(-1, 2)

        b = cv2.undistortPoints(
            right[i], p["K2"], p["D2"],
            R=p["R2"], P=p["P2"]
        ).reshape(-1, 2)

        dy = a[:, 1] - b[:, 1]

        errors.extend(np.abs(dy))
        signed.extend(dy)
        disparities.extend(a[:, 0] - b[:, 0])

        print(
            f"Pair {ids[i]} | "
            f"Median={np.median(abs(dy)):.4f} px | "
            f"P95={np.percentile(abs(dy),95):.4f} px"
        )

    e = np.asarray(errors)

    print("\nSUMMARY")
    print(f"Pairs: {len(indices)}")
    print(f"Corners: {len(e)}")
    print(f"Signed mean: {np.mean(signed):.6f} px")
    print(f"MAE: {e.mean():.6f} px")
    print(f"Median: {np.median(e):.6f} px")
    print(f"RMS: {np.sqrt(np.mean(e**2)):.6f} px")
    print(f"P95: {np.percentile(e,95):.6f} px")
    print(f"Maximum: {e.max():.6f} px")

    for threshold in (0.5, 1.0, 2.0, 3.0):
        print(
            f"Within {threshold} px: "
            f"{100*np.mean(e <= threshold):.2f}%"
        )

    print(
        f"Positive disparities: "
        f"{100*np.mean(np.array(disparities)>0):.2f}%"
    )

    return e


evaluate("NEW CALIBRATION - TRAINING", new, training)

with np.load(old_file) as old:

    old_errors = evaluate(
        "OLD CALIBRATION - VALIDATION",
        old, validation
    )

new_errors = evaluate(
    "NEW CALIBRATION - VALIDATION",
    new, validation
)

print("\n========== FINAL COMPARISON ==========")

print(
    f"Old median: {np.median(old_errors):.6f} px"
)

print(
    f"New median: {np.median(new_errors):.6f} px"
)

print(
    f"Old P95: {np.percentile(old_errors,95):.6f} px"
)

print(
    f"New P95: {np.percentile(new_errors,95):.6f} px"
)

print("\nNew calibration saved:")
print(output)

print("\nPrevious calibration was NOT modified.")
