"""Adaptive depth-distribution obstacle segmentation."""

import cv2
import numpy as np

from detection.obstacles import (
    ObstacleDetector,
    DetectionResult
)


class AdaptiveObstacleDetector(ObstacleDetector):

    def __init__(
        self,
        P1,
        origin=(0, 0),
        settings=None
    ):

        super().__init__(P1, origin, settings)

        self.histogram_step = 0.01
        self.minimum_peak_distance = 0.10
        self.maximum_valley_ratio = 0.25
        self.minimum_population = 0.10

    def find_split(self, values):

        low, high = np.percentile(
            values, [1, 99]
        )

        if high - low < self.minimum_peak_distance:
            return None

        bins = max(
            3,
            int(np.ceil(
                (high - low) / self.histogram_step
            ))
        )

        histogram, edges = np.histogram(
            values,
            bins=bins,
            range=(low, high)
        )

        smooth = cv2.GaussianBlur(
            histogram.astype(np.float32)[None, :],
            (5, 1),
            1.0
        ).ravel()

        centers = (
            edges[:-1] + edges[1:]
        ) / 2

        padded = np.pad(
            smooth, (1, 1),
            constant_values=-1
        )

        peaks = np.flatnonzero(
            (padded[1:-1] > padded[:-2])
            & (padded[1:-1] >= padded[2:])
        )

        best_split = None
        best_score = 0.0

        for i, first in enumerate(peaks):

            for second in peaks[i+1:]:

                if (
                    centers[second] - centers[first]
                    < self.minimum_peak_distance
                ):
                    continue

                valley = first + np.argmin(
                    smooth[first:second+1]
                )

                smaller_peak = min(
                    smooth[first],
                    smooth[second]
                )

                if smaller_peak <= 0:
                    continue

                ratio = (
                    smooth[valley] / smaller_peak
                )

                if ratio > self.maximum_valley_ratio:
                    continue

                threshold = centers[valley]

                fraction = np.mean(
                    values <= threshold
                )

                if min(
                    fraction, 1-fraction
                ) < self.minimum_population:
                    continue

                score = (
                    smaller_peak * (1-ratio)
                )

                if score > best_score:

                    best_score = score
                    best_split = float(threshold)

        return best_split

    def detect(self, depth, confidence):

        initial = super().detect(
            depth, confidence
        )

        labels = np.zeros(
            depth.shape,
            dtype=np.int32
        )

        obstacles = []

        for original in initial.obstacles:

            region = (
                initial.labels
                == original.identifier
            )

            values = depth[region]

            threshold = self.find_split(values)

            if threshold is None:

                original.identifier = (
                    len(obstacles) + 1
                )

                labels[region] = original.identifier
                obstacles.append(original)

                continue

            groups = (
                region & (depth <= threshold),
                region & (depth > threshold)
            )

            for group in groups:

                restricted = np.where(
                    group, confidence, 0
                )

                separated = super().detect(
                    depth, restricted
                )

                for obstacle in separated.obstacles:

                    mask = (
                        separated.labels
                        == obstacle.identifier
                    )

                    obstacle.identifier = (
                        len(obstacles) + 1
                    )

                    labels[mask] = obstacle.identifier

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
