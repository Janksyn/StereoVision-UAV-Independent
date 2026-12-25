"""Depth-aware obstacle segmentation."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectionSettings:
    confidence_min: float = 128.0
    distance_min: float = 0.58
    distance_max: float = 5.0
    minimum_area: int = 100
    absolute_tolerance: float = 0.05
    relative_tolerance: float = 0.03


@dataclass
class Obstacle:
    identifier: int
    bbox: tuple
    area: int
    distance: float
    median_depth: float
    position: tuple
    width: float
    height: float


@dataclass
class DetectionResult:
    obstacles: list
    labels: np.ndarray
    valid: np.ndarray
    unknown: np.ndarray


class ObstacleDetector:

    def __init__(self, P1, origin=(0, 0), settings=None):

        self.settings = settings or DetectionSettings()

        projection = np.asarray(P1, dtype=np.float64)

        self.fx = float(projection[0, 0])
        self.fy = float(projection[1, 1])

        self.cx = float(projection[0, 2]) - origin[0]
        self.cy = float(projection[1, 2]) - origin[1]

    def compatible(self, first, second):

        cfg = self.settings

        tolerance = np.maximum(
            cfg.absolute_tolerance,
            cfg.relative_tolerance
            * np.minimum(first, second)
        )

        return np.abs(first - second) <= tolerance

    def detect(self, depth, confidence):

        cfg = self.settings

        height, width = depth.shape

        valid = (
            np.isfinite(depth)
            & (confidence >= cfg.confidence_min)
            & (depth >= cfg.distance_min)
            & (depth <= cfg.distance_max)
        )

        horizontal = (
            valid[:, :-1]
            & valid[:, 1:]
            & self.compatible(
                depth[:, :-1],
                depth[:, 1:]
            )
        )

        vertical = (
            valid[:-1, :]
            & valid[1:, :]
            & self.compatible(
                depth[:-1, :],
                depth[1:, :]
            )
        )

        # Encode valid pixels and compatible connections
        # in an expanded four-connected grid.

        graph = np.zeros(
            (2 * height - 1, 2 * width - 1),
            dtype=np.uint8
        )

        graph[::2, ::2] = valid
        graph[::2, 1::2] = horizontal
        graph[1::2, ::2] = vertical

        count, graph_labels = cv2.connectedComponents(
            graph,
            connectivity=4,
            ltype=cv2.CV_32S
        )

        labels = graph_labels[::2, ::2].copy()

        areas = np.bincount(
            labels.ravel(),
            minlength=count
        )

        accepted = np.flatnonzero(
            areas >= cfg.minimum_area
        )

        accepted = accepted[accepted != 0]

        output_labels = np.zeros(
            depth.shape,
            dtype=np.int32
        )

        obstacles = []

        for label in accepted:

            ys, xs = np.nonzero(labels == label)

            z = depth[ys, xs]

            x = (xs - self.cx) * z / self.fx
            y = (ys - self.cy) * z / self.fy

            x1 = int(xs.min())
            x2 = int(xs.max())
            y1 = int(ys.min())
            y2 = int(ys.max())

            identifier = len(obstacles) + 1

            obstacle = Obstacle(
                identifier=identifier,
                bbox=(x1, y1, x2, y2),
                area=len(z),
                distance=float(np.percentile(z, 10)),
                median_depth=float(np.median(z)),
                position=(
                    float(np.median(x)),
                    float(np.median(y)),
                    float(np.median(z))
                ),
                width=float(x.max() - x.min()),
                height=float(y.max() - y.min())
            )

            obstacles.append(obstacle)

            output_labels[ys, xs] = identifier

        obstacles.sort(
            key=lambda item: item.distance
        )

        return DetectionResult(
            obstacles=obstacles,
            labels=output_labels,
            valid=valid,
            unknown=~valid
        )
