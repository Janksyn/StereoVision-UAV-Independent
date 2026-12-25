# StereoVision-UAV-Independent

Experimental real-time stereo vision for UAV obstacle detection using two synchronized OV9281 monochrome cameras and a Raspberry Pi 5.

## 1. Scope

The project integrates synchronized acquisition, calibrated stereo rectification, semi-global block matching (SGBM), weighted least-squares (WLS) disparity refinement and sector-based obstacle depth estimation. It is a research prototype, not a flight-qualified collision avoidance system. The research focuses on system integration, experimental evaluation and optimization for embedded operation.

## 2. Hardware and software

- Raspberry Pi 5 with two OV9281 cameras on CSI interfaces.
- Python 3, NumPy, Picamera2, libcamera and OpenCV with the `ximgproc` module.
- Recorded test environment: OpenCV 4.10.0, libcamera v0.8.0+rpt20261104, libpisp v1.8.0.

Check the runtime dependencies on the target Raspberry Pi:

```bash
python3 -c 'import cv2, numpy, picamera2; from libcamera import controls, Transform; assert hasattr(cv2.ximgproc, "createRightMatcher"); assert hasattr(cv2.ximgproc, "createDisparityWLSFilter"); print(cv2.__version__, numpy.__version__, controls.rpi.SyncModeEnum)'
```

The camera stack must support `SyncMode`, `SyncReady` and `SensorTimestamp`. A clean-system installation procedure has not yet been validated.

## 3. Execution

From the project root on the configured Raspberry Pi:

```bash
python3 stereo_fast_v5.py
```

Open `http://<raspberry-pi-ip>:8080` in a browser on the local network for the MJPEG visualization. For headless operation:

```bash
python3 stereo_fast_v5.py --no-display
```

The terminal reports valid sector depths and angles every two seconds. Detection itself runs once per accepted stereo pair. The HTTP service has no authentication and binds to all interfaces; use a trusted local network.

## 4. Runtime architecture

```text
OV9281 left + right
        |
Synchronized Picamera2 acquisition
        |
Fixed-point rectification (ROI)
        |
Left and right SGBM disparity
        |
WLS refinement
        |
Spatial support + disparity histogram per sector
        |
Calibrated axial depth and angular sector
        +---- Terminal report
        +---- Optional asynchronous visualization / JPEG / HTTP
```

| Parameter | Current V5 |
|---|---|
| Acquisition | 640 x 400, YUV420, luminance plane |
| Camera roles | Camera 1 client/left; camera 0 server/right |
| Image transforms | hflip=False, vflip=False |
| Frame rate | 15 Hz |
| Pair timestamp tolerance | 1000 us |
| ROI | x=160, y=100, width=320, height=200 |
| SGBM | 3WAY, 128 disparities, block size 1 |
| P1 / P2 | 8 / 32 |
| Uniqueness / speckle area / range | 10 / 100 / 2 |
| disp12MaxDiff / preFilterCap | 1 / 31 |
| WLS lambda / sigmaColor | 8000 / 1.5 |
| OpenCV threads | 2 |
| Sectors | 16 |
| Configured axial depth interval | 0.60–20 m |
| Visualization | Up to 5 FPS, JPEG quality 80 |
| Terminal report | 0.5 Hz |

Acquisition accepts a pair only when both cameras report synchronization readiness and the absolute timestamp difference is within tolerance. The image processing loop is independent of the visualization workers. Single-entry queues discard stale visualization items rather than accumulating them.

## 5. Mathematical formulation

For rectified stereo with zero disparity offset, axial depth is `Z = f B / d`, where `f` is focal length in pixels, `B` is baseline in metres and `d` is disparity in pixels. The implementation uses the calibrated Q matrix directly, including its offset term:

```text
Z = Q[2,3] / (Q[3,2] * D/16 + Q[3,3])
```

Here `D` is the OpenCV fixed-point disparity, with 16 units per pixel. Sector angle is `atan((u - cx)/fx)`, using the sector midpoint and the ROI-adjusted principal point. This is an optical-frame bearing; Z is axial depth, not Euclidean range. Physical left/right mapping must be verified on the installed rig.

The detector rejects disparities outside the configured depth interval, requires at least six valid samples in a 3 x 3 neighbourhood, and divides the ROI into 16 sectors across the horizontal field of view. Each sector requires at least 12 samples; adjacent one-pixel disparity bins are combined and the nearest supported bin is selected. The mean selected disparity is converted to depth. Missing measurements remain unknown, not free space.

## 6. Calibration

The supplied `calibration/stereo_20261223-204406.npz` belongs to the experimental camera rig. It contains Q, P1 and rectification maps used by the runtime. A different camera mounting, focus, image orientation or resolution requires calibration verification or recalibration.

The saved dataset contains 71 stereo pairs, with 56 used for calibration and 15 held out for validation (IDs 001, 006, 011, 016, 021, 026, 031, 036, 041, 046, 051, 056, 061, 066, 071). The calibration scripts are `tests/auto_capture_calibration.py`, `tests/calibrate_saved_pairs.py` and `tests/calibrate_joint.py`. Refer to these scripts for calibration settings and command-line options.

| Calibration metric | Result |
|---|---:|
| Initial individual left RMS | 0.327665 px |
| Initial individual right RMS | 0.289307 px |
| Joint stereo RMS | 0.330807 px |
| Rectified focal length | 398.1509 px |
| Baseline | 186.0202 mm |

Held-out validation (810 corners):

| Metric | Old | Separate calibration | Joint calibration |
|---|---:|---:|---:|
| Vertical MAE (px) | 7.569763 | 2.694896 | 0.147415 |
| Median (px) | 7.610931 | 2.463501 | 0.107468 |
| RMS (px) | 7.902431 | 3.260891 | 0.201285 |
| P95 (px) | 11.100927 | 6.298575 | 0.419657 |
| Within 0.5 px | 0.25% | 9.63% | 96.79% |

Source: `docs/validation/17_calibration_20261223-204129.txt` and `18_joint_calibration_20261223-204405.txt`.

## 7. Experimental development history

The following stages refer to the numbered records in `docs/validation/`. Earlier results used earlier calibration and detector implementations; they must not be interpreted as final V5 accuracy.

| Stage | Experiment and outcome |
|---|---|
| 02 | Synthetic shifts of 20–100 px: RAW MAE 0.0341–0.0355 px; WLS MAE 0.0311–0.0327 px. Coverage approximately 59.4%. |
| 03 | Initial synchronization timeout; subsequent test accepted 300 pairs at 14.999 FPS, zero discarded requests, mean absolute offset 23.58 us, P95 36 us, maximum 64 us. |
| 04 | Floating-point versus fixed-point maps: mean wall time 2.4992 vs 2.0007 ms; CPU reduction 20.52%; zero pixel differences over 10,240,000 comparisons. |
| 05 | Initial feature-based epipolar validation: 712 correspondences; median vertical error decreased from 4.5362 to 2.8017 px, but RMS increased. |
| 06 | Chessboard detection initially failed. Subsequent tests exposed inconsistent rectification; later tests achieved median residual 0.1033 px and P95 0.2673 px in one 540-corner run. |
| 07 | Synthetic metric reconstruction and crop consistency passed; negative and zero disparities rejected. This validates arithmetic, not physical accuracy. |
| 08 | Direct Z versus XYZ: mean wall time 0.3314 vs 3.3463 ms, CPU reduction 90.05%, identical invalid masks, numerical MAE 0.000113 mm. |
| 09 | Integrated pipeline: 300 pairs, 14.983 FPS, mean processing 21.5422 ms, P95 26.2535 ms, process CPU 69.09%. |
| 10 | Physical reference 0.920 m: WLS MAE 125.09, 66.26 and 40.24 mm across three runs, with low and variable coverage (17.36%, 1.59%, 1.69%). |
| 11 | 29 matching configurations on 30 pairs; confidence threshold strongly affected coverage and error. |
| 12 | 48 confidence configurations evaluated; high zero-confidence fractions exposed reliability limitations. |
| 13 | Widths 320/480/640 tested: reported WLS ROI widths 192/352/512; CPU times 39.48/71.85/97.15 ms. |
| 14 | Corner depth test initially accepted zero pairs; later accepted 30, but median vertical error 3.1465 px and corner-depth MAE 98.756 mm against provisional 0.970 m reference. |
| 15 | Spatial epipolar analysis found signed mean offset 3.1328 px and horizontal slope 0.020755 px/px. |
| 16 | Geometry diagnosis found disagreement between stored and current camera pose. Current-pose rectification reduced median residual to approximately 0.09 px in diagnostic runs. |
| 17 | Separate camera calibration followed by stereo calibration; improvement insufficient on held-out data. |
| 18 | Joint calibration; held-out median 0.107468 px, P95 0.419657 px. Adopted calibration file. |
| 20 | Synthetic detector tests passed adjacent obstacle separation, unknown-region identification and continuous sloped surface tests; mean detection 3.6103 ms. |
| 21–22 | Live obstacle detection and comparison of detector implementations on recorded scenes. |
| 23–25 | Optimized detection, single-pass detection and fragment analysis. |
| 26 | Fragment merging preserved assigned pixels, valid/unknown masks and original components in recorded tests. Consolidated wall time 10.912 ms (V4) vs 11.620 ms (V5). |
| 27 | Live component-based V5 and web tests: processing means 30.300–36.244 ms, detection means 8.948–14.821 ms, process CPU 113.87–125.62%. |
| 29 | Disparity-count sweep (32–128): wall time 12.434–18.263 ms, CPU time 24.855–36.510 ms. |
| 30 | Thread sweep: 32 disparities with 1/2/4 threads yielded 22.084/12.494/7.458 ms wall time; outputs reported equivalent. |
| 32 | Lightweight WLS-disabled experiments with 64 disparities: headless processing 37.418–45.015 ms; high obstacle counts exposed fragmentation. |

### Subsequent fast sector-based implementation

The `stereo_fast` series is distinct from the earlier component-based detector V5 in stage 27. The fast implementation integrates ROI rectification, SGBM/WLS and direct sector estimation. V3 introduced asynchronous, client-dependent visualization; V5 changed terminal presentation.

Later V3 console measurements recorded approximately 15 FPS, 64–72% process CPU, 20–24 ms processing and 1.25–1.53 ms detection. These measurements characterize V3 rather than the final V5 implementation. CPU percentages are one-core equivalents, not whole-system CPU load. Coverage was approximately 60% in those scenes.

## 8. Known limitations

- A 320-pixel matching ROI with 128 disparities leaves a substantial invalid left border; approximately six of 16 sectors lacked valid readings in recent tests. Unknown sectors must not be interpreted as clear space.
- The configured 0.60–20 m interval is not a validated detection range. With the calibrated geometry, expected disparities are approximately 123.44 px at 0.60 m and 3.70 px at 20 m.
- Physical depth accuracy, orientation consistency with the saved calibration and physical left/right correspondence require further verification. Earlier metric errors and synthetic tests do not establish final accuracy.
- No validated MAVLink output, flight-controller integration or autonomous collision avoidance is included in this snapshot.
- The terminal report is slower than the detection loop. Some unused timing accumulators in the current V5 are not reset per reporting interval; they are not used to produce the displayed sector results.
- Historical scripts may require earlier calibration files or original module paths. Reproduction of every historical test from this organized directory has not been verified.

## 9. Repository layout

```text
stereo_fast_v5.py     Current executable
stereo/               Acquisition and historical processing modules
calibration/          Current and historical calibrations; captured calibration dataset
tests/                Calibration, validation and benchmark scripts
detection/            Historical obstacle detector implementations
stereo_fast.py        Earlier fast implementation
stereo_fast_v2.py     Earlier fast implementation (V2)
stereo_fast_v3.py     Earlier fast implementation (V3)
.gitignore            Python-generated and temporary file exclusions
visualization/        Visualization package
docs/validation/      Experimental logs, images and datasets
```

The historical scripts remain at the project root to preserve their relative calibration paths. Historical tests referencing `calibration/calibracao_stereo_185mm.npz` retain that file; the original backup and intermediate `stereo_20261223-204130.npz` are also retained. The current runtime uses `stereo_20261223-204406.npz`. 

## 10. Technical foundations and attribution

The implementation builds on established stereo vision methods and the software libraries listed below.

### References and upstream software

- Hirschmüller, H. (2008). Stereo Processing by Semiglobal Matching and Mutual Information. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 30(2), 328–341. [DOI: 10.1109/TPAMI.2007.1166](https://doi.org/10.1109/TPAMI.2007.1166).
- OpenCV 4.10.0: [StereoSGBM API](https://docs.opencv.org/4.10.0/d2/d85/classcv_1_1StereoSGBM.html).
- OpenCV 4.10.0: [DisparityWLSFilter API](https://docs.opencv.org/4.10.0/d9/d51/classcv_1_1ximgproc_1_1DisparityWLSFilter.html). The WLS refinement and right-matcher creation use the existing OpenCV implementation.
- Raspberry Pi: [Picamera2 source repository](https://github.com/raspberrypi/picamera2) and [Picamera2 Library manual](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf). These are upstream references for camera configuration, acquisition and synchronization.
- [NumPy documentation](https://numpy.org/doc/stable/): numerical arrays and vectorized operations.
- Python standard library: [http.server](https://docs.python.org/3/library/http.server.html), [threading](https://docs.python.org/3/library/threading.html) and [queue](https://docs.python.org/3/library/queue.html), used for asynchronous MJPEG delivery.

### Project contributions

The project focuses on synchronized stereo acquisition, experimental calibration of the camera rig, depth-aware obstacle segmentation, sector-based depth estimation and computational optimization for real-time embedded operation. The successive source versions, calibration datasets and experimental records document the development and evaluation of these methods.
