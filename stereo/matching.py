"""Stereo correspondence and disparity refinement."""

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np


@dataclass(frozen=True)
class MatchingSettings:
    disparity_count: int = 128
    window_size: int = 1
    uniqueness: int = 10
    speckle_area: int = 100
    speckle_tolerance: int = 2
    consistency_limit: int = 1
    derivative_limit: int = 31
    regularization: float = 8000.0
    edge_sensitivity: float = 1.5


@dataclass
class StereoResult:
    left: np.ndarray
    right: np.ndarray
    refined: np.ndarray
    confidence: np.ndarray
    matching_ms: float
    refinement_ms: float


class StereoEstimator:

    def __init__(self, settings=None):

        self.settings = settings or MatchingSettings()
        cfg = self.settings

        if cfg.disparity_count <= 0 or cfg.disparity_count % 16:
            raise ValueError("Invalid disparity count")

        if cfg.window_size < 1 or cfg.window_size % 2 == 0:
            raise ValueError("Invalid matching window")

        window_area = cfg.window_size ** 2

        self.primary = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=cfg.disparity_count,
            blockSize=cfg.window_size,
            P1=8 * window_area,
            P2=32 * window_area,
            uniquenessRatio=cfg.uniqueness,
            speckleWindowSize=cfg.speckle_area,
            speckleRange=cfg.speckle_tolerance,
            disp12MaxDiff=cfg.consistency_limit,
            preFilterCap=cfg.derivative_limit,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

        self.secondary = cv2.ximgproc.createRightMatcher(
            self.primary
        )

        self.refiner = cv2.ximgproc.createDisparityWLSFilter(
            self.primary
        )

        self.refiner.setLambda(cfg.regularization)
        self.refiner.setSigmaColor(cfg.edge_sensitivity)

    def estimate(self, reference, companion):

        start = perf_counter()

        forward = self.primary.compute(
            reference, companion
        )

        backward = self.secondary.compute(
            companion, reference
        )

        matched = perf_counter()

        refined = self.refiner.filter(
            forward, reference, None, backward
        )

        confidence = self.refiner.getConfidenceMap()

        finished = perf_counter()

        return StereoResult(
            left=forward,
            right=backward,
            refined=refined,
            confidence=confidence,
            matching_ms=(matched-start)*1000,
            refinement_ms=(finished-matched)*1000,
        )
