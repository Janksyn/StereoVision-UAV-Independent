"""Direct longitudinal depth calculation."""

import numpy as np


class DepthEstimator:

    def __init__(self, Q):

        matrix = np.asarray(Q, dtype=np.float64)

        if matrix.shape != (4, 4):
            raise ValueError("Invalid Q matrix")

        if not np.allclose(matrix[2, :3], 0):
            raise ValueError("Unsupported Q numerator")

        if not np.allclose(matrix[3, :2], 0):
            raise ValueError("Unsupported Q denominator")

        self.numerator = np.float32(matrix[2, 3])
        self.coefficient = np.float32(matrix[3, 2] / 16)
        self.constant = np.float32(matrix[3, 3])

    def estimate(self, disparity):

        denominator = (
            disparity.astype(np.float32)
            * self.coefficient
            + self.constant
        )

        depth = np.full(
            disparity.shape,
            np.nan,
            dtype=np.float32
        )

        valid = (
            (disparity > 0)
            & (denominator != 0)
        )

        np.divide(
            self.numerator,
            denominator,
            out=depth,
            where=valid
        )

        depth[
            ~np.isfinite(depth) | (depth <= 0)
        ] = np.nan

        return depth
