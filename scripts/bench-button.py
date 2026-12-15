"""Synthetic voice through real recognition, AX and a live AppKit fixture.

The sole authorized action is a press on the fixture's Counter button.
No physical user approval, mic input or speaker playback in this benchmark.
"""

import selectors
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import Quartz as q

from localdive.vision.assistant import direct
from localdive.vision.control import Control, foreground
from localdive.vision.feed import Vision
from localdive.vision.voice import Decoder, synthesizer
from localdive.voice.audio import BLOCK, SAMPLE_RATE

if sys.argv[1:] != ["--live-fixture"]:
    sys.exit("Pass --live-fixture to run against the temporary test window.")

tts = synthesizer()
observed = []
decoder = Decoder(observed.append, lambda: None, lambda text: None)
fixture = Path("tests/fixtures/vision_button.py")
process = subprocess.Popen([sys.executable, fixture, "--static"], stdout=subprocess.PIPE, bufsize=0)
cancelled = False


def cancel():
    global cancelled
    cancelled = True


def valid():
    return not cancelled and process.poll() is None and foreground()[1] == process.pid


def spin():
    q.CFRunLoopRunInMode(q.kCFRunLoopDefaultMode, 0.002, False)


ctl = Control(cancel, cancel)
vision = Vision(semantic=False)
times = []
try:
    for _ in range(60):
        spin()
        if valid() and "Counter" in ctl.targets():
            break
        time.sleep(0.05)
    assert valid()
    ctl.start()
    vision.start()
    with selectors.DefaultSelector() as poll:
        poll.register(process.stdout, selectors.EVENT_READ)
        for i in range(10):
            observed.clear()
            speech = tts.generate("Click counter.", sid=i % 3)
            data = np.array(speech.samples)
            samples = np.interp(
                np.arange(0, len(data), speech.sample_rate / SAMPLE_RATE),
                np.arange(len(data)),
                data,
            )
            audio = np.pad(samples, (8000, 16000)).astype(np.float32)
            active = np.flatnonzero(np.abs(audio) > np.max(np.abs(audio)) * 0.02)
            start = time.monotonic()
            onset, end = start + active[[0, -1]] / SAMPLE_RATE
            for j in range(0, len(audio), BLOCK):
                spin()
                time.sleep(max(0, start + (j + BLOCK) / SAMPLE_RATE - time.monotonic()))
                decoder.feed(audio[j : j + BLOCK])
                if observed:
                    break
            if not valid():
                raise RuntimeError("Interrupted by user or focus change.")
            if not observed or direct(observed[0]) != dict(kind="click", target="counter"):
                print("Miss", observed, flush=True)
                continue
            frame = vision.latest()
            assert frame, vision.error

            def ready(frame=frame):
                current = vision.latest()
                return valid() and current and current.signature == frame.signature

            try:
                ctl.execute(dict(kind="click", target="Counter"), ready, True)
            except RuntimeError as exc:
                print("Cancelled", exc, flush=True)
                continue
            assert poll.select(2) and process.stdout.readline().strip() == b"pressed"
            finish = time.monotonic()
            times.append([(finish - onset) * 1000, (finish - end) * 1000])
            print("Pressed", times[-1], flush=True)
finally:
    ctl.stop()
    vision.stop()
    process.terminate()
    process.wait()
if times:
    print("n, median/p95 since onset and end", len(times), np.percentile(times, [50, 95], axis=0))
