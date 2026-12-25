import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from stereo.acquisition import StereoCapture

offsets = []
discarded = 0

with StereoCapture() as capture:

    print("Waiting for synchronization...", flush=True)

    capture.read()

    start = perf_counter()
    cpu_start = process_time()

    for index in range(300):

        frame = capture.read()

        offsets.append(frame.offset_us)
        discarded += frame.discarded

        if (index + 1) % 30 == 0:
            print(
                f"Pairs: {index+1:3d} | "
                f"Offset: {frame.offset_us:+.1f} us | "
                f"Discarded: {discarded}",
                flush=True
            )

    elapsed = perf_counter() - start
    cpu = process_time() - cpu_start

offsets = np.asarray(offsets)
absolute = np.abs(offsets)

print("\n========== ACQUISITION VALIDATION ==========")
print(f"Accepted pairs: {len(offsets)}")
print(f"Discarded requests: {discarded}")
print(f"Elapsed: {elapsed:.3f} s")
print(f"Effective FPS: {len(offsets)/elapsed:.3f}")
print(f"CPU utilization: {100*cpu/elapsed:.2f}%")
print(f"Mean signed offset: {offsets.mean():.3f} us")
print(f"Mean absolute offset: {absolute.mean():.3f} us")
print(f"Median absolute offset: {np.median(absolute):.3f} us")
print(f"RMS offset: {np.sqrt(np.mean(offsets**2)):.3f} us")
print(f"P95 absolute offset: {np.percentile(absolute,95):.3f} us")
print(f"Maximum absolute offset: {absolute.max():.3f} us")
