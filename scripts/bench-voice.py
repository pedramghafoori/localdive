"""Synthetic speech to local action decision, no device I/O or desktop execution."""

import json
import time
from collections import defaultdict

import numpy as np

from localdive.vision.assistant import direct
from localdive.vision.voice import Decoder, synthesizer
from localdive.voice.audio import BLOCK, SAMPLE_RATE


def run():
    times = defaultdict(list)
    clock = time.perf_counter
    tts = synthesizer()
    observed = []
    failures = []
    streaming_hits = 0

    class Comparison(Decoder):
        def refine(self, text, samples):
            nonlocal streaming_hits
            if direct(text) == direct(task):
                streaming_hits += 1
            return super().refine(text, samples)

    decoder = Comparison(
        lambda text: observed.append((direct(text), clock(), text)),
        lambda: times["interrupt"].append((clock() - onset) * 1000),
        lambda _: None,
    )
    hits = 0
    tasks = ("scroll down", "scroll up", "open calculator", "press tab") * 3
    for idx, task in enumerate(tasks):
        started = clock()
        speech = tts.generate(task, sid=(0, 2, 6)[idx // 4])
        times["synthesize"].append((clock() - started) * 1000)
        samples = np.array(speech.samples)
        audio = np.interp(
            np.arange(0, samples.size, speech.sample_rate / SAMPLE_RATE),
            np.arange(samples.size),
            samples,
        )
        audio = np.pad(audio, (SAMPLE_RATE // 2, SAMPLE_RATE)).astype(np.float32)
        active = np.flatnonzero(np.abs(audio) > np.max(np.abs(audio)) * 0.02)
        observed.clear()
        start = clock()
        onset, end = start + active[[0, -1]] / SAMPLE_RATE
        for i in range(0, len(audio), BLOCK):
            time.sleep(max(0, start + (i + BLOCK) / SAMPLE_RATE - clock()))
            decoder.feed(audio[i : i + BLOCK])
        if len(observed) == 1 and observed[0][0] == direct(task):
            hits += 1
            times["onset_to_decision"].append((observed[0][1] - onset) * 1000)
            times["end_to_decision"].append((observed[0][1] - end) * 1000)
        else:
            failures.append([task, [result[2] for result in observed]])
    print(
        json.dumps(
            dict(
                correct=hits,
                streaming_correct=streaming_hits,
                failures=failures,
                total=len(tasks),
                milliseconds={
                    k: dict(
                        n=len(v), median=round(np.median(v), 2), p95=round(np.percentile(v, 95), 2)
                    )
                    for k, v in times.items()
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
