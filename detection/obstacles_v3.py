"""Optimized adaptive depth segmentation."""

import cv2
import numpy as np

from detection.obstacles import (
    Obstacle,
    DetectionResult
)

from detection.obstacles_v2 import (
    AdaptiveObstacleDetector
)


class OptimizedObstacleDetector(AdaptiveObstacleDetector):

    def connected_regions(self, depth, valid):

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

            ys, xs = np.nonzero(labels == label)

            yield ys, xs

    def describe(self, depth, ys, xs, identifier):

        z = depth[ys, xs]

        x = (xs - self.cx) * z / self.fx
        y = (ys - self.cy) * z / self.fy

        p10, median = np.percentile(z, [10, 50])

        return Obstacle(
            identifier=identifier,
            bbox=(
                int(xs.min()),
                int(ys.min()),
                int(xs.max()),
                int(ys.max())
            ),
            area=len(z),
            distance=float(p10),
            median_depth=float(median),
            position=(
                float(np.median(x)),
                float(np.median(y)),
                float(median)
            ),
            width=float(x.max() - x.min()),
            height=float(y.max() - y.min())
        )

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
                depth, ys, xs, identifier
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

            groups = (
                region & (local_depth <= threshold),
                region & (local_depth > threshold)
            )

            for group in groups:

                for local_y, local_x in (
                    self.connected_regions(
                        local_depth, group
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
