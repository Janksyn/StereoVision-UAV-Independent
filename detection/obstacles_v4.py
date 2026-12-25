"""Single-pass adaptive depth subdivision."""

import cv2
import numpy as np

from detection.obstacles import DetectionResult
from detection.obstacles_v3 import OptimizedObstacleDetector


class SinglePassObstacleDetector(OptimizedObstacleDetector):

    def connected_regions(
        self,
        depth,
        valid,
        partition=None
    ):

        height, width = depth.shape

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

        if partition is not None:

            horizontal &= (
                partition[:, :-1]
                == partition[:, 1:]
            )

            vertical &= (
                partition[:-1, :]
                == partition[1:, :]
            )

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

        labels = graph_labels[::2, ::2]

        areas = np.bincount(
            labels.ravel(),
            minlength=count
        )

        accepted = np.flatnonzero(
            areas >= self.settings.minimum_area
        )

        for label in accepted:

            if label == 0:
                continue

            ys, xs = np.nonzero(
                labels == label
            )

            yield ys, xs

    def detect(self, depth, confidence):

        cfg = self.settings

        valid = (
            np.isfinite(depth)
            & (confidence >= cfg.confidence_min)
            & (depth >= cfg.distance_min)
            & (depth <= cfg.distance_max)
        )

        labels = np.zeros(
            depth.shape,
            dtype=np.int32
        )

        obstacles = []

        def register(ys, xs):

            identifier = len(obstacles) + 1

            obstacle = self.describe(
                depth,
                ys,
                xs,
                identifier
            )

            obstacles.append(obstacle)
            labels[ys, xs] = identifier

        for ys, xs in self.connected_regions(
            depth, valid
        ):

            values = depth[ys, xs]

            threshold = self.find_split(values)

            if threshold is None:

                register(ys, xs)
                continue

            x1 = int(xs.min())
            x2 = int(xs.max()) + 1

            y1 = int(ys.min())
            y2 = int(ys.max()) + 1

            local_depth = depth[y1:y2, x1:x2]

            region = np.zeros(
                local_depth.shape,
                dtype=bool
            )

            region[ys-y1, xs-x1] = True

            partition = (
                local_depth > threshold
            )

            for local_y, local_x in (
                self.connected_regions(
                    local_depth,
                    region,
                    partition
                )
            ):

                register(
                    local_y + y1,
                    local_x + x1
                )

        obstacles.sort(
            key=lambda item: item.distance
        )

        return DetectionResult(
            obstacles=obstacles,
            labels=labels,
            valid=valid,
            unknown=~valid
        )
