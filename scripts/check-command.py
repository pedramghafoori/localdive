"""Opt-in command integration. Substitute generated audio at the microphone callback.

Run the actual listener, command worker, live display, input monitor, Calculator
launch, foreground check and speech output. Only allow "open Calculator".
"""

import sys
import threading
import time
from unittest.mock import Mock

import numpy as np
import Quartz as q

from localdive.vision.assistant import Assistant, direct
from localdive.vision.control import Control, foreground
from localdive.vision.feed import Vision
from localdive.vision.voice import Voice, synthesizer
from localdive.voice.audio import BLOCK, SAMPLE_RATE

if sys.argv[1:] != ["--open-calculator"]:
    sys.exit("Pass --open-calculator to run this local test.")
speech = synthesizer().generate("Open calculator.", sid=0)
data = np.asarray(speech.samples)
samples = np.interp(
    np.arange(0, len(data), speech.sample_rate / SAMPLE_RATE), np.arange(len(data)), data
)
audio = np.pad(samples, (8000, 16000)).astype(np.float32)
events = []


def status(message):
    events.append(message)
    print(message, flush=True)


feed = Vision(semantic=False)
assistant = Assistant(feed, status)


def command(text):
    if direct(text) == {"kind": "open", "app": "Calculator"}:
        assistant.submit(text)
    else:
        status("Unrecognized test command")


voice = Voice(command, assistant.interrupt, status)
voice.recorder = Mock()
voice.recorder.open.side_effect = lambda: voice._capture(np.zeros(BLOCK, dtype=np.float32))
assistant.voice = voice
control = Control(assistant.interrupt, assistant.stop)
assistant.control = control
try:
    control.start()
    feed.start()
    voice.start()
    threading.Thread(target=assistant.worker, daemon=True).start()
    started = time.monotonic()
    for j in range(0, len(audio), BLOCK):
        q.CFRunLoopRunInMode(q.kCFRunLoopDefaultMode, 0.005, False)
        time.sleep(max(0, started + (j + BLOCK) / SAMPLE_RATE - time.monotonic()))
        voice._capture(audio[j : j + BLOCK])
    for _ in range(250):
        q.CFRunLoopRunInMode(q.kCFRunLoopDefaultMode, 0.02, False)
        if "Answer • Opened Calculator" in events and not voice.playing:
            break
    if "Answer • Opened Calculator" not in events or foreground()[0] != "Calculator":
        raise RuntimeError("Calculator launch was not verified")
    if any(s.startswith("Cannot speak") for s in events):
        raise RuntimeError("Audio output failed")
finally:
    assistant.stop()
    control.stop()
    feed.stop()
    voice.stop()
