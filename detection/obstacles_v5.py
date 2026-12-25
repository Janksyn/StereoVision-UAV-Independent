"""Spatial and depth-constrained fragment merging."""

import cv2
import numpy as np

from detection.obstacles import DetectionResult
from detection.obstacles_v4 import SinglePassObstacleDetector


class FragmentMergingDetector(SinglePassObstacleDetector):

    def __init__(
        self,
        P1,
        origin=(0, 0),
        settings=None,
        maximum_gap=6.0,
        maximum_depth_difference=0.030
    ):

        super().__init__(P1, origin, settings)

        self.maximum_gap = maximum_gap
        self.maximum_depth_difference = (
            maximum_depth_difference
        )

    @staticmethod
    def bbox_gap(a, b):

        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b

        dx = max(
            0,
            ax1 - bx2,
            bx1 - ax2
        )

        dy = max(
            0,
            ay1 - by2,
            by1 - ay2
        )

        return np.hypot(dx, dy)

    def pixel_gap(self, labels, a, b):

        x1 = min(a.bbox[0], b.bbox[0])
        y1 = min(a.bbox[1], b.bbox[1])

        x2 = max(a.bbox[2], b.bbox[2]) + 1
        y2 = max(a.bbox[3], b.bbox[3]) + 1

        local = labels[y1:y2, x1:x2]

        mask_a = local == a.identifier
        mask_b = local == b.identifier

        distances = cv2.distanceTransform(
            (~mask_a).astype(np.uint8),
            cv2.DIST_L2,
            cv2.DIST_MASK_PRECISE
        )

        return float(distances[mask_b].min())

    def detect(self, depth, confidence):

        initial = super().detect(
            depth, confidence
        )

        objects = initial.obstacles
        count = len(objects)

        if count < 2:
            return initial

        parent = list(range(count))

        minimum_depth = [
            obj.median_depth for obj in objects
        ]

        maximum_depth = minimum_depth.copy()

        def find(index):

            while parent[index] != index:

                parent[index] = parent[
                    parent[index]
                ]

                index = parent[index]

            return index

        candidates = []

        for i in range(count):

            a = objects[i]

            for j in range(i + 1, count):

                b = objects[j]

                dz = abs(
                    a.median_depth
                    - b.median_depth
                )

                if dz > self.maximum_depth_difference:
                    continue

                if self.bbox_gap(
                    a.bbox, b.bbox
                ) > self.maximum_gap:
                    continue

                gap = self.pixel_gap(
                    initial.labels, a, b
                )

                if gap <= self.maximum_gap:

                    candidates.append(
                        (dz, gap, i, j)
                    )

        if not candidates:
            return initial

        candidates.sort()

        for _, _, i, j in candidates:

            first = find(i)
            second = find(j)

            if first == second:
                continue

            low = min(
                minimum_depth[first],
                minimum_depth[second]
            )

            high = max(
                maximum_depth[first],
                maximum_depth[second]
            )

            if (
                high - low
                > self.maximum_depth_difference
            ):
                continue

            parent[second] = first

            minimum_depth[first] = low
            maximum_depth[first] = high

        groups = {}

        for i, obstacle in enumerate(objects):

            root = find(i)

            groups.setdefault(
                root, []
            ).append(obstacle)

        labels = np.zeros(
            depth.shape,
            dtype=np.int32
        )

        obstacles = []

        for members in groups.values():

            identifier = len(obstacles) + 1

            if len(members) == 1:

                obstacle = members[0]

                mask = (
                    initial.labels
                    == obstacle.identifier
                )

                obstacle.identifier = identifier

                labels[mask] = identifier

            else:

                ids = [
                    item.identifier
                    for item in members
                ]

                mask = np.isin(
                    initial.labels, ids
                )

                ys, xs = np.nonzero(mask)

                obstacle = self.describe(
                    depth,
                    ys,
                    xs,
                    identifier
                )

                labels[ys, xs] = identifier

            obstacles.append(obstacle)

        obstacles.sort(
            key=lambda item: item.distance
        )

        return DetectionResult(
            obstacles=obstacles,
            labels=labels,
            valid=initial.valid,
            unknown=initial.unknown
        )
