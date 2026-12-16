"""Replay delayed synthesized feedback and simultaneous commands entirely in RAM."""

import json

import numpy as np

from localdive.vision.assistant import direct
from localdive.vision.voice import Decoder, PlaybackReference, synthesizer
from localdive.voice.audio import BLOCK, SAMPLE_RATE


def run():
    tts = synthesizer()
    rng = np.random.default_rng(36)
    heard, interrupts = [], []
    decoder = Decoder(heard.append, lambda: interrupts.append(True), lambda _: None)

    def speech(text, sid):
        result = tts.generate(text, sid=sid)
        samples = np.asarray(result.samples)
        return np.interp(
            np.arange(0, len(samples), result.sample_rate / SAMPLE_RATE),
            np.arange(len(samples)),
            samples,
        ).astype(np.float32)

    def replay(audio, reference=None, spoken=False):
        heard.clear()
        interrupts.clear()
        decoder.reset()
        for i in range(0, len(audio), BLOCK):
            chunk = audio[i : i + BLOCK]
            if reference and reference.matches(
                chunk, reference.recent[0][0] + (i + BLOCK) / SAMPLE_RATE
            ):
                chunk = np.zeros_like(chunk)
            decoder.feed(chunk, spoken)

    noise = rng.normal(0, 0.01, 30 * SAMPLE_RATE).astype(np.float32)
    replay(noise)
    results = {
        "noise_seconds": 30,
        "noise_commands": len(heard),
        "noise_interrupts": len(interrupts),
        "echo_trials": 0,
        "echo_commands": 0,
        "echo_interrupts": 0,
        "overlap_trials": 0,
        "overlap_interrupts": 0,
        "overlap_correct": 0,
        "overlap_wrong": 0,
    }
    spoken = "Open calculator and check the display."
    output = speech(spoken, 0)
    reference = PlaybackReference()
    reference.remember(output, SAMPLE_RATE)
    for delay_ms in (32, 100, 210):
        echo = np.pad(output * 0.15, (delay_ms * SAMPLE_RATE // 1000, SAMPLE_RATE))
        echo += 0.25 * np.roll(echo, 227)
        echo += rng.normal(0, 0.0004, echo.size).astype(np.float32)
        replay(echo, reference, spoken)
        results["echo_trials"] += 1
        results["echo_commands"] += len(heard)
        results["echo_interrupts"] += len(interrupts)
        for command in ("scroll down", "press tab", "scroll up", "open safari"):
            # The speaker continues throughout; actual playback would stop on detected speech.
            user = np.pad(speech(command, 2), (SAMPLE_RATE // 2, SAMPLE_RATE))
            mixed = echo.copy()
            mixed[: min(len(user), len(mixed))] += user[: len(mixed)]
            replay(mixed, reference, spoken)
            results["overlap_trials"] += 1
            results["overlap_interrupts"] += int(bool(interrupts))
            if len(heard) == 1 and direct(heard[0]) == direct(command):
                results["overlap_correct"] += 1
            elif heard:
                results["overlap_wrong"] += 1
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
