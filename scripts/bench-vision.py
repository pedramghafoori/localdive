"""Run from repository root. Records counts/timing only, no desktop content."""

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import threading
import time

from Foundation import NSProcessInfo

from localdive.perception.screen import MSSScreen
from localdive.vision.feed import Vision


def dist(values):
    if not values:
        return {"n": 0}
    return dict(
        n=len(values),
        median=round(statistics.median(values), 2),
        p95=round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 2),
    )


def run(mode, seconds, synthetic):
    timings, cpu, rss, gpu, thermal = [], [], [], [], []
    off = threading.Event()

    def monitor():
        while not off.wait(1):
            jobs = subprocess.check_output(["ps", "-axo", "pid,ppid,%cpu,rss,comm"], text=True)
            procs = [line.split(None, 4) for line in jobs.splitlines()[1:]]
            match = [
                r
                for r in procs
                if str(os.getpid()) in r[:2]
                or r[-1].split("/")[-1] in ("ollama", "ollama_llama_server")
            ]
            cpu.append(sum(float(r[2]) for r in match))
            rss.append(sum(int(r[3]) for r in match) / 1024)
            data = subprocess.check_output(
                ["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"], text=True
            )
            m = re.search(r'"Device Utilization %"=(\d+)', data)
            if m:
                gpu.append(int(m[1]))
            thermal.append(int(NSProcessInfo.processInfo().thermalState()))

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()

    def record(frame, selected):
        timings.append(1000 * (time.monotonic() - frame.time))

    begin = time.monotonic()
    if mode == "A":
        screen = MSSScreen()
        try:
            while time.monotonic() - begin < seconds:
                start = time.monotonic()
                screen.capture(1)
                timings.append(1000 * (time.monotonic() - start))
        finally:
            screen.backend.close()
        counts = dict(frames=len(timings))
        latencies = []
    else:
        feed = Vision(
            semantic=mode in ("C", "D", "E"),
            replay=seconds * 30 if synthetic else 0,
            on_frame=record,
        )
        feed.adaptive = mode == "E"
        if mode == "C":
            feed.preview_width = 640
            feed.tokens = 60
        feed.start()
        try:
            feed.done.wait(seconds + 1 if synthetic else seconds)
            if feed.error:
                raise RuntimeError(feed.error)
            if synthetic:
                summary = feed.summary().lower()
                print("Synthetic only:", summary, file=__import__("sys").stderr)
            counts = feed.stats.copy()
            latencies = list(feed.latencies)
        finally:
            feed.stop()
    elapsed = time.monotonic() - begin
    off.set()
    thread.join()
    print(
        json.dumps(
            dict(
                mode=mode,
                synthetic=synthetic,
                seconds=round(elapsed, 2),
                **counts,
                fps=round(counts["frames"] / elapsed, 2),
                semantic_fps=round(counts.get("inferred", 0) / elapsed, 3),
                capture_or_detect_ms=dist(timings),
                infer_ms=dist([x * 1000 for x in latencies]),
                cpu=dist(cpu),
                rss_MiB=dist(rss),
                system_gpu=dist(gpu),
                mean_gpu=round(statistics.mean(gpu), 2) if gpu else None,
                inference_seconds=round(sum(latencies), 2),
                max_thermal=max(thermal, default=None),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modes")
    p.add_argument("seconds", type=int)
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args()
    for mode in args.modes:
        if mode not in "ABCDE" or (args.synthetic and mode == "A"):
            p.error("use ABCDE live, BCDE replay")
        run(mode, args.seconds, args.synthetic)
