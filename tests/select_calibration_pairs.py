from pathlib import Path

import cv2
import numpy as np
import csv

ROOT = Path(__file__).resolve().parents[1]

folder = ROOT / "calibration/auto_capture_20261223-202029"

cv2.setNumThreads(2)

records = []
coverageL = np.zeros((400, 640), np.uint8)
coverageR = np.zeros((400, 640), np.uint8)


def inspect(img, corners, coverage):

    pts = corners.reshape(-1, 2)

    hull = cv2.convexHull(pts.astype(np.float32))

    area = cv2.contourArea(hull)

    mask = np.zeros(img.shape, np.uint8)

    cv2.fillConvexPoly(
        mask, np.round(hull).astype(np.int32), 255
    )

    cv2.bitwise_or(coverage, mask, dst=coverage)

    lap = cv2.Laplacian(img, cv2.CV_64F)

    pixels = img[mask > 0].astype(np.float64)

    contrast = pixels.std()

    focus = lap[mask > 0].var()

    normalized_focus = focus / max(contrast**2, 1.0)

    center = pts.mean(axis=0)

    return focus, normalized_focus, area, center


for path in sorted(folder.glob("corners_*.npz")):

    index = path.stem.split("_")[-1]

    left = cv2.imread(
        str(folder / f"left_{index}.png"), 0
    )

    right = cv2.imread(
        str(folder / f"right_{index}.png"), 0
    )

    if left is None or right is None:
        print(f"Missing images: {index}")
        continue

    with np.load(path) as p:
        cornersL = p["left"]
        cornersR = p["right"]

    fL, nL, aL, cL = inspect(
        left, cornersL, coverageL
    )

    fR, nR, aR, cR = inspect(
        right, cornersR, coverageR
    )

    records.append({
        "pair": index,
        "focusL": fL,
        "focusR": fR,
        "normalizedL": nL,
        "normalizedR": nR,
        "areaL": aL,
        "areaR": aR,
        "centerL_x": cL[0],
        "centerL_y": cL[1],
        "centerR_x": cR[0],
        "centerR_y": cR[1],
        "score": min(nL, nR)
    })

if not records:
    raise RuntimeError("No valid pairs")

ranked = sorted(
    records,
    key=lambda r: r["score"],
    reverse=True
)

csvpath = folder / "quality_report.csv"

with open(csvpath, "w", newline="") as f:

    writer = csv.DictWriter(
        f, fieldnames=records[0].keys()
    )

    writer.writeheader()
    writer.writerows(ranked)

print("\n========== QUALITY ANALYSIS ==========")
print(f"Total pairs: {len(records)}")

for key in (
    "focusL", "focusR",
    "normalizedL", "normalizedR",
    "areaL", "areaR"
):

    values = np.array([r[key] for r in records])

    print(
        f"{key:15s} "
        f"MIN={values.min():.4f} "
        f"P10={np.percentile(values,10):.4f} "
        f"MEDIAN={np.median(values):.4f} "
        f"MAX={values.max():.4f}"
    )

print("\n=== SENSOR COVERAGE ===")

print(
    f"Left: "
    f"{100*np.mean(coverageL > 0):.2f}%"
)

print(
    f"Right: "
    f"{100*np.mean(coverageR > 0):.2f}%"
)

print("\n=== 10 LOWEST SHARPNESS SCORES ===")

for r in ranked[-10:][::-1]:

    print(
        f"Pair {r['pair']} | "
        f"L={r['focusL']:.2f} | "
        f"R={r['focusR']:.2f} | "
        f"Score={r['score']:.6f}"
    )

mosaic = np.hstack((coverageL, coverageR))

cv2.imwrite(
    str(folder / "sensor_coverage.png"),
    mosaic
)

print(f"\nReport: {csvpath}")

cv2.namedWindow(
    "Sensor coverage", cv2.WINDOW_NORMAL
)

cv2.imshow("Sensor coverage", mosaic)

print("Press Q to close.")

cv2.waitKey(0)
cv2.destroyAllWindows()
