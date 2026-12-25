"""Lightweight stereo processing for embedded obstacle detection."""

import cv2
import numpy as np

from detection.obstacles import Obstacle, DetectionResult


class LightweightStereo:

    def __init__(
        self,
        calibration_file,
        origin=(160, 100),
        size=(320, 200),
        disparity_count=64,
        distance_min=1.20,
        distance_max=20.0,
        minimum_area=100
    ):

        self.origin = origin
        self.size = size
        self.distance_min = distance_min
        self.distance_max = distance_max
        self.minimum_area = minimum_area

        x, y = origin
        w, h = size

        with np.load(calibration_file) as data:

            P1 = data["P1"].copy()
            Q = data["Q"].copy()

            self.left_maps = cv2.convertMaps(
                data["mapLx"][y:y+h, x:x+w],
                data["mapLy"][y:y+h, x:x+w],
                cv2.CV_16SC2
            )

            self.right_maps = cv2.convertMaps(
                data["mapRx"][y:y+h, x:x+w],
                data["mapRy"][y:y+h, x:x+w],
                cv2.CV_16SC2
            )

        self.fx = float(P1[0, 0])
        self.fy = float(P1[1, 1])
        self.cx = float(P1[0, 2]) - x
        self.cy = float(P1[1, 2]) - y

        self.q_num = float(Q[2, 3])
        self.q_coef = float(Q[3, 2])
        self.q_offset = float(Q[3, 3])

        def disparity_at(z):
            return (
                self.q_num / z - self.q_offset
            ) / self.q_coef

        self.disparity_low = int(
            np.ceil(disparity_at(distance_max)*16)
        )

        self.disparity_high = int(
            np.floor(disparity_at(distance_min)*16)
        )

        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=disparity_count,
            blockSize=1,
            P1=8,
            P2=32,
            disp12MaxDiff=1,
            preFilterCap=31,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )

        self.band_width = 32
        self.band_stride = 16

    def rectify(self, left, right):

        left = cv2.remap(
            left,
            *self.left_maps,
            cv2.INTER_LINEAR
        )

        right = cv2.remap(
            right,
            *self.right_maps,
            cv2.INTER_LINEAR
        )

        return left, right

    def disparity(self, left, right):

        return self.matcher.compute(left, right)

    def valid_mask(self, disparity):

        return (
            (disparity > 0)
            & (disparity >= self.disparity_low)
            & (disparity <= self.disparity_high)
        )

    def metric_depth(self, disparity):

        return self.q_num / (
            disparity.astype(np.float32)
            * (self.q_coef / 16.0)
            + self.q_offset
        )

    def describe(self, disparity, ys, xs, identifier):

        z = self.metric_depth(
            disparity[ys, xs]
        )

        x = (xs-self.cx)*z/self.fx
        y = (ys-self.cy)*z/self.fy

        distance, median = np.percentile(
            z, [10, 50]
        )

        return Obstacle(
            identifier=identifier,
            bbox=(
                int(xs.min()),
                int(ys.min()),
                int(xs.max()),
                int(ys.max())
            ),
            area=len(z),
            distance=float(distance),
            median_depth=float(median),
            position=(
                float(np.median(x)),
                float(np.median(y)),
                float(median)
            ),
            width=float(x.max()-x.min()),
            height=float(y.max()-y.min())
        )

    def detect(self, disparity):

        valid = self.valid_mask(disparity)

        labels = np.zeros(
            disparity.shape, dtype=np.int32
        )

        obstacles = []

        height, width = disparity.shape

        tile_width = 20
        tile_height = 20
        minimum_support = 20

        for y0 in range(0, height, tile_height):
            for x0 in range(0, width, tile_width):

                y1 = min(y0 + tile_height, height)
                x1 = min(x0 + tile_width, width)

                region = disparity[y0:y1, x0:x1]
                mask = valid[y0:y1, x0:x1]

                values = region[mask]

                if values.size < minimum_support:
                    continue

                nearest = np.partition(
                    values, values.size - minimum_support
                )[-minimum_support]

                selected = mask & (region >= nearest)

                ys, xs = np.nonzero(selected)

                ys += y0
                xs += x0

                identifier = len(obstacles) + 1

                obstacle = self.describe(
                    disparity, ys, xs, identifier
                )

                obstacles.append(obstacle)
                labels[ys, xs] = identifier

        obstacles.sort(key=lambda item: item.distance)

        return DetectionResult(
            obstacles=obstacles,
            labels=labels,
            valid=valid,
            unknown=~valid
        )

    def depth_image(self, disparity):

        valid = self.valid_mask(disparity)

        depth = np.full(
            disparity.shape,
            np.nan,
            dtype=np.float32
        )

        depth[valid] = self.metric_depth(
            disparity[valid]
        )

        return depth
