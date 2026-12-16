"""Time cancellation of a real pending local vision request on a generated image."""

import statistics
import threading
import time

from PIL import Image

from localdive.vision.assistant import infer
from localdive.vision.models import PLAN

image = Image.new("RGB", (900, 600), "navy")
latency = []
for _ in range(10):
    cancel = threading.Event()
    requested = []

    def stop(cancel=cancel, requested=requested):
        requested.append(time.perf_counter())
        cancel.set()

    timer = threading.Timer(0.16, stop)
    timer.start()
    try:
        infer(
            PLAN, "Describe this image in two hundred words.", image, "Describe the image.", cancel
        )
    except InterruptedError:
        latency.append((time.perf_counter() - requested[0]) * 1000)
    finally:
        timer.cancel()
        timer.join()
    time.sleep(0.15)
if len(latency) != 10:
    raise RuntimeError(f"{len(latency)} requests interrupted before completion")
print("Request cancellation n=10 median/p95 ms", statistics.median(latency), max(latency))
