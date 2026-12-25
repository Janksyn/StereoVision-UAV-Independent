"""Synchronized stereo image acquisition."""

from dataclasses import dataclass

import numpy as np

from picamera2 import Picamera2
from libcamera import controls, Transform


@dataclass
class StereoFrame:
    left: np.ndarray
    right: np.ndarray
    offset_us: float
    discarded: int


class StereoCapture:

    def __init__(self, fps=15, tolerance_us=1000):

        self.width = 640
        self.height = 400
        self.tolerance_ns = tolerance_us * 1000

        self.left = Picamera2(1)
        self.right = Picamera2(0)

        for camera, role in (
            (self.left, controls.rpi.SyncModeEnum.Client),
            (self.right, controls.rpi.SyncModeEnum.Server),
        ):

            config = camera.create_video_configuration(
                main={
                    "size": (self.width, self.height),
                    "format": "YUV420",
                },
                transform=Transform(
                    hflip=False,
                    vflip=False,
                ),
                controls={
                    "FrameRate": float(fps),
                    "SyncMode": role,
                },
                buffer_count=4,
            )

            camera.configure(config)

    def __enter__(self):

        self.left.start()

        try:
            self.right.start()
        except BaseException:
            self.left.stop()
            raise

        return self

    def __exit__(self, *args):

        try:
            self.right.stop()
        finally:
            self.left.stop()

    def read(self):

        requests = [None, None]
        cameras = [self.left, self.right]
        discarded = 0

        try:

            for _ in range(300):

                for index, camera in enumerate(cameras):

                    if requests[index] is None:
                        requests[index] = camera.capture_request()

                metadata = [
                    request.get_metadata()
                    for request in requests
                ]

                timestamps = [
                    item["SensorTimestamp"]
                    for item in metadata
                ]

                offset = timestamps[0] - timestamps[1]

                ready = [
                    bool(item.get("SyncReady", False))
                    for item in metadata
                ]

                if all(ready) and abs(offset) <= self.tolerance_ns:

                    images = [
                        request.make_array("main")[
                            :self.height, :self.width
                        ].copy()
                        for request in requests
                    ]

                    return StereoFrame(
                        left=images[0],
                        right=images[1],
                        offset_us=offset / 1000.0,
                        discarded=discarded,
                    )

                if not all(ready):
                    indices = [
                        i for i in range(2)
                        if not ready[i]
                    ]
                else:
                    indices = [
                        0 if offset < 0 else 1
                    ]

                for index in indices:
                    requests[index].release()
                    requests[index] = None
                    discarded += 1

            raise TimeoutError(
                "Unable to obtain synchronized stereo pair"
            )

        finally:

            for request in requests:
                if request is not None:
                    request.release()
