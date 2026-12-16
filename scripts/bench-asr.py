"""Paired in-memory English recognition comparison. No device or desktop access."""

import argparse
import json
import re
from collections import defaultdict
from time import perf_counter

import numpy as np

from localdive.vision.voice import synthesizer
from localdive.voice.audio import BLOCK, SAMPLE_RATE
from localdive.voice.models import (
    DEFAULT_VAD,
    FINAL_STT,
    PARAKEET,
    PARAKEET_EN,
    WHISPER,
    ensure_models,
    get,
    missing,
    model_path,
)
from localdive.voice.stt import SherpaSTT, build_recognizer
from localdive.voice.vad import SileroVad

CANDIDATES = FINAL_STT, PARAKEET, PARAKEET_EN, WHISPER
COMMANDS = (
    "open calculator",
    "scroll up",
    "scroll down",
    "press tab",
    "open safari",
    "show me what changed on my screen",
    "cancel",
    "do not click save",
)


def normalize(text):
    return re.findall("[a-z]+", text.lower())


def compare(install):
    if install:
        ensure_models(CANDIDATES)
    if missing(CANDIDATES):
        raise SystemExit("Run scripts/setup-voice.sh, then rerun with --install.")
    tts = synthesizer()
    engines = {
        key: SherpaSTT(build_recognizer(get(key), model_path(key), num_threads=4))
        for key in CANDIDATES
    }
    rng = np.random.default_rng(1234)
    durations = defaultdict(list)
    results = defaultdict(lambda: defaultdict(int))
    counts = defaultdict(int)
    vad = SileroVad(model_path(DEFAULT_VAD), min_speech=0.064, min_silence=0.224)
    for sid in (0, 2, 6):
        for task in COMMANDS:
            speech = tts.generate(task, sid=sid)
            samples = np.array(speech.samples)
            audio = np.interp(
                np.arange(0, len(samples), speech.sample_rate / SAMPLE_RATE),
                np.arange(len(samples)),
                samples,
            )
            rms = np.sqrt(np.mean(audio**2))
            audio = np.pad(audio, (SAMPLE_RATE // 2, SAMPLE_RATE))
            for condition, sigma in (("clean", 0), ("15dB", rms * 10 ** (-15 / 20))):
                counts[condition] += 1
                clip = (audio + rng.normal(0, sigma, audio.size)).astype(np.float32)
                vad.reset()
                segments = [
                    seg for i in range(0, len(clip), BLOCK) for seg in vad.feed(clip[i : i + BLOCK])
                ]
                if len(segments) != 1:
                    continue
                segment = np.pad(segments[0], SAMPLE_RATE // 5)
                for key, engine in engines.items():
                    start = perf_counter()
                    text = engine.transcribe(segment, SAMPLE_RATE)
                    durations[key].append(1000 * (perf_counter() - start))
                    results[key][condition] += int(normalize(text) == normalize(task))
    print(
        json.dumps(
            dict(
                samples=counts,
                exact=results,
                inference_ms={
                    k: dict(
                        n=len(v), median=round(np.median(v), 2), p95=round(np.percentile(v, 95), 2)
                    )
                    for k, v in durations.items()
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--install", action="store_true", help="Fetch comparison models if missing")
    compare(parser.parse_args().install)
