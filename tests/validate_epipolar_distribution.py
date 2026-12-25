from pathlib import Path
from datetime import datetime
import cv2
import numpy as np

cv2.setNumThreads(2)

output = Path("docs/validation")

with np.load(
    output / "14_fullframe_dataset_20261223-184154.npz"
) as data:
    images_l = data["left"].copy()
    images_r = data["right"].copy()

pattern = (9, 6)

all_left = []
all_right = []

def detect(image):
    found, corners = cv2.findChessboardCornersSB(
        image, pattern,
        cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if not found:
        return None

    points = corners.reshape(-1, 2)

    if points[0, 0] > points[-1, 0]:
        points = points[::-1]

    return points.copy()

for left, right in zip(images_l, images_r):

    pl = detect(left)
    pr = detect(right)

    if pl is not None and pr is not None:
        all_left.append(pl)
        all_right.append(pr)

if not all_left:
    raise RuntimeError("No valid checkerboard pairs")

pl = np.mean(all_left, axis=0)
pr = np.mean(all_right, axis=0)

dy = pl[:, 1] - pr[:, 1]
dx = pl[:, 0] - pr[:, 0]

lines = []

def log(message):
    print(message, flush=True)
    lines.append(str(message))

log("========== EPIPOLAR DISTRIBUTION ==========")
log(f"Valid pairs: {len(all_left)}/{len(images_l)}")
log(f"Mean signed error: {np.mean(dy):.4f} px")
log(f"Median signed error: {np.median(dy):.4f} px")
log(f"Minimum: {np.min(dy):.4f} px")
log(f"Maximum: {np.max(dy):.4f} px")
log(f"Spatial STD: {np.std(dy):.4f} px")

log("\nCORNER | LEFT X | LEFT Y | DX | DY")

for i in range(len(pl)):
    log(
        f"{i+1:02d} | "
        f"{pl[i,0]:7.2f} | "
        f"{pl[i,1]:7.2f} | "
        f"{dx[i]:7.3f} | "
        f"{dy[i]:7.3f}"
    )

A = np.column_stack([
    np.ones(len(pl)),
    pl[:, 0] - np.mean(pl[:, 0]),
    pl[:, 1] - np.mean(pl[:, 1])
])

coef = np.linalg.lstsq(A, dy, rcond=None)[0]
residual = dy - A @ coef

log("\n========== SPATIAL MODEL ==========")
log(f"Constant offset: {coef[0]:.4f} px")
log(f"Horizontal slope: {coef[1]:.6f} px/px")
log(f"Vertical slope: {coef[2]:.6f} px/px")
log(f"Residual RMS: {np.sqrt(np.mean(residual**2)):.4f} px")

preview = cv2.cvtColor(
    images_l[0], cv2.COLOR_GRAY2BGR
)

for point, error in zip(pl, dy):

    x, y = np.rint(point).astype(int)

    color = (
        (0, 255, 0) if abs(error) <= 1
        else (0, 255, 255) if abs(error) <= 2
        else (0, 0, 255)
    )

    cv2.circle(preview, (x, y), 3, color, -1)

    cv2.putText(
        preview, f"{error:.1f}",
        (x+3, y-3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.30, color, 1
    )

stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

report = output / f"15_epipolar_distribution_{stamp}.txt"
image = output / f"15_epipolar_distribution_{stamp}.png"

report.write_text("\n".join(lines)+"\n")
cv2.imwrite(str(image), preview)

print("\nVALIDATION COMPLETE")
print("Report:", report)
print("Image:", image)

cv2.imshow("Epipolar error distribution", preview)
cv2.waitKey(0)
cv2.destroyAllWindows()
