"""Calibrated stereo image rectification."""

from pathlib import Path

import cv2
import numpy as np


class StereoRectifier:

    def __init__(self, calibration_file, fixed_point=True):

        self.fixed_point = fixed_point

        with np.load(
            Path(calibration_file),
            allow_pickle=False
        ) as calibration:

            self.width, self.height = map(
                int, calibration["image_size"]
            )

            self.Q = calibration["Q"].copy()
            self.P1 = calibration["P1"].copy()
            self.P2 = calibration["P2"].copy()

            self.baseline = float(
                calibration["baseline"]
            )

            self.focal_length = float(
                self.P1[0, 0]
            )

            self.maps = (
                (
                    calibration["mapLx"].copy(),
                    calibration["mapLy"].copy()
                ),
                (
                    calibration["mapRx"].copy(),
                    calibration["mapRy"].copy()
                )
            )

        expected = (self.height, self.width)

        for horizontal, vertical in self.maps:

            if horizontal.shape != expected:
                raise ValueError("Invalid horizontal map")

            if vertical.shape != expected:
                raise ValueError("Invalid vertical map")

        if self.fixed_point:

            self.maps = tuple(
                cv2.convertMaps(
                    horizontal,
                    vertical,
                    cv2.CV_16SC2
                )
                for horizontal, vertical in self.maps
            )

    def rectify(self, left, right):

        expected = (self.height, self.width)

        if left.shape != expected:
            raise ValueError("Invalid left image size")

        if right.shape != expected:
            raise ValueError("Invalid right image size")

        images = (left, right)

        return tuple(
            cv2.remap(
                image,
                maps[0],
                maps[1],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT
            )
            for image, maps in zip(images, self.maps)
        )
