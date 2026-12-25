"""Metric reconstruction from fixed-point stereo disparity."""

import cv2
import numpy as np


class MetricReconstructor:

    def __init__(self, Q, origin=(0, 0)):

        matrix = np.asarray(Q, dtype=np.float64)

        if matrix.shape != (4, 4):
            raise ValueError("Q must have shape (4, 4)")

        translation = np.eye(4, dtype=np.float64)

        translation[0, 3] = origin[0]
        translation[1, 3] = origin[1]

        self.Q = matrix @ translation

    def reconstruct(self, disparity):

        pixels = disparity.astype(np.float32) / 16.0

        points = cv2.reprojectImageTo3D(
            pixels,
            self.Q,
            handleMissingValues=False
        )

        valid = (
            (pixels > 0)
            & np.isfinite(points).all(axis=2)
            & (points[:, :, 2] > 0)
        )

        points[~valid] = np.nan

        return points
