import sys
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stereo.matching import StereoEstimator, MatchingSettings
from stereo.depth import DepthEstimator

cv2.setNumThreads(2)

PATTERN = (9, 6)
REFERENCE = 0.970

output = ROOT / "docs/validation"

with np.load(
    output / "14_fullframe_dataset_20261223-184154.npz"
) as data:
    images_l = data["left"].copy()
    images_r = data["right"].copy()

with np.load(
    ROOT / "calibration/calibracao_stereo_185mm.npz"
) as calibration:
    Q = calibration["Q"].copy()
    P1 = calibration["P1"].copy()
    P2 = calibration["P2"].copy()
    T = calibration["T"].copy()

depth = DepthEstimator(Q)

matcher = StereoEstimator(
    MatchingSettings(derivative_limit=63)
)

matcher.refiner.setLRCthresh(48)
matcher.refiner.setDepthDiscontinuityRadius(0)

focal = P1[0, 0]
baseline = abs(P2[0, 3] / P2[0, 0])

stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
lines = []

def log(message):
    print(message, flush=True)
    lines.append(str(message))

log("========== CORNER DEPTH VALIDATION ==========")
log(f"Provisional reference: {REFERENCE:.3f} m")
log(f"Focal length: {focal:.6f} px")
log(f"Rectified baseline: {baseline*1000:.6f} mm")
log(f"Translation norm: {np.linalg.norm(T)*1000:.6f} mm")
log(f"Expected disparity: {focal*baseline/REFERENCE:.4f} px")

records = {
    "CORNERS": [],
    "RAW": [],
    "WLS": [],
    "RAW_CONF": [],
    "WLS_CONF": []
}

vertical_errors = []
raw_disparity_errors = []
wls_disparity_errors = []

accepted = 0
last_preview = None

def detect(image):

    found, corners = cv2.findChessboardCornersSB(
        image, PATTERN,
        cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if not found:
        return None

    points = corners.reshape(-1, 2)

    if points[0, 0] > points[-1, 0]:
        points = points[::-1]

    return points.copy()

for index, (left, right) in enumerate(
    zip(images_l, images_r), start=1
):

    corners_l = detect(left)
    corners_r = detect(right)

    if corners_l is None or corners_r is None:
        log(f"Frame {index}: checkerboard not detected")
        continue

    disparity = corners_l[:, 0] - corners_r[:, 0]
    vertical = np.abs(corners_l[:, 1] - corners_r[:, 1])

    if not np.all(disparity > 0):
        log(f"Frame {index}: invalid corner disparity")
        continue

    corner_depth = focal*baseline/disparity

    vertical_errors.extend(vertical.tolist())

    records["CORNERS"].append(
        float(np.median(corner_depth))
    )

    result = matcher.estimate(left, right)

    raw_depth = depth.estimate(result.left)
    wls_depth = depth.estimate(result.refined)

    raw_disp = result.left.astype(np.float32)/16
    wls_disp = result.refined.astype(np.float32)/16

    x = np.rint(corners_l[:, 0]).astype(int)
    y = np.rint(corners_l[:, 1]).astype(int)

    x = np.clip(x, 0, left.shape[1]-1)
    y = np.clip(y, 0, left.shape[0]-1)

    confidence = result.confidence[y, x] >= 128

    for name, image, disp_image, errors in (
        ("RAW", raw_depth, raw_disp, raw_disparity_errors),
        ("WLS", wls_depth, wls_disp, wls_disparity_errors)
    ):

        values = image[y, x]
        finite = np.isfinite(values)

        if np.any(finite):

            records[name].append(
                float(np.median(values[finite]))
            )

            errors.extend(
                (disp_image[y, x][finite]
                 - disparity[finite]).tolist()
            )

        reliable = finite & confidence

        if np.any(reliable):

            records[name+"_CONF"].append(
                float(np.median(values[reliable]))
            )

    accepted += 1

    log(
        f"Frame {index:02d} | "
        f"Disparity: {np.median(disparity):.3f} px | "
        f"Depth: {np.median(corner_depth):.4f} m | "
        f"Vertical error: {np.median(vertical):.3f} px | "
        f"Confident corners: {np.count_nonzero(confidence)}/54"
    )

    preview_l = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    preview_r = cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)

    cv2.drawChessboardCorners(
        preview_l, PATTERN,
        corners_l.reshape(-1, 1, 2), True
    )

    cv2.drawChessboardCorners(
        preview_r, PATTERN,
        corners_r.reshape(-1, 1, 2), True
    )

    last_preview = np.hstack((preview_l, preview_r))

log("\n========== SUMMARY ==========")
log(f"Accepted pairs: {accepted}/{len(images_l)}")

if vertical_errors:

    log(
        f"Median vertical error: "
        f"{np.median(vertical_errors):.4f} px"
    )

    log(
        f"P95 vertical error: "
        f"{np.percentile(vertical_errors, 95):.4f} px"
    )

for name, values in records.items():

    v = np.asarray(values)

    log(f"\n{name}")
    log(f"Frames: {len(v)}/{len(images_l)}")

    if len(v):

        error = v-REFERENCE

        log(f"Mean depth: {np.mean(v):.6f} m")
        log(f"Median depth: {np.median(v):.6f} m")
        log(f"Bias: {np.mean(error)*1000:.3f} mm")
        log(f"MAE: {np.mean(np.abs(error))*1000:.3f} mm")

    if len(v) > 1:
        log(f"STD: {np.std(v, ddof=1)*1000:.3f} mm")

for name, errors in (
    ("RAW", raw_disparity_errors),
    ("WLS", wls_disparity_errors)
):

    if errors:

        e = np.asarray(errors)

        log(f"\n{name} vs CORNER DISPARITY")
        log(f"Compared corners: {len(e)}")
        log(f"Bias: {np.mean(e):.4f} px")
        log(f"MAE: {np.mean(np.abs(e)):.4f} px")
        log(f"RMSE: {np.sqrt(np.mean(e**2)):.4f} px")

report = output / f"14_corner_depth_{stamp}.txt"

report.write_text("\n".join(lines)+"\n")

if last_preview is not None:

    image_path = output / f"14_corner_depth_{stamp}.png"
    cv2.imwrite(str(image_path), last_preview)

print("\nVALIDATION COMPLETE")
print("Report:", report)
