"""Run OpenBMB's native duplex test with generated local speech and UI only."""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image

from localdive.vision.feed import FEED
from localdive.vision.voice import synthesizer
from localdive.voice.audio import SAMPLE_RATE

BUILD = Path(__file__).resolve().parents[1] / "build"
UPSTREAM = BUILD / "omni"
MODEL = BUILD / "omni-model/MiniCPM-o-4_5-Q4_K_M.gguf"
COUNT = 20


def write_wav(path, samples):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "NONE"))
        out.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


def synthesize(tts, text, sid):
    speech = tts.generate(text, sid=sid)
    data = np.asarray(speech.samples)
    return np.interp(
        np.arange(0, len(data), speech.sample_rate / SAMPLE_RATE), np.arange(len(data)), data
    )


def fixtures(folder):
    tts = synthesizer()
    write_wav(
        folder / "reference.wav",
        synthesize(tts, "You can ask me about changes in this application.", 2),
    )
    stream = np.zeros(COUNT * SAMPLE_RATE)
    for second, question in [
        (4, "What did the brief notification say?"),
        (12, "What is the title at the top left now?"),
    ]:
        speech = synthesize(tts, question, 0)
        start = second * SAMPLE_RATE
        stream[start : start + len(speech)] = speech
    # Each native frame here represents one second of audio. Deliberately align
    # a sample with the 200 ms toast so the model has evidence for recall.
    with subprocess.Popen([FEED, "--replay", "150"], stdout=subprocess.PIPE) as source:
        for n in range(150):
            meta = json.loads(source.stdout.readline())
            w, h, stride = meta["width"], meta["height"], meta["stride"]
            data = source.stdout.read(h * stride)
            if n % 30 == 0:
                frame = Image.frombytes("RGB", (w, h), data, "raw", "BGRX", stride)
                frame.thumbnail((768, 480))
            if n % 30 == 29:
                idx = n // 30
                frame.save(folder / f"ui_{idx:04}.jpg", quality=94)
        if source.wait():
            raise RuntimeError("Synthetic feed failed")
    for idx, samples in enumerate(stream.reshape(COUNT, -1)):
        write_wav(folder / f"ui_{idx:04}.wav", samples)
        if idx >= 5:
            (folder / f"ui_{idx:04}.jpg").write_bytes((folder / "ui_0004.jpg").read_bytes())


def report(log):
    # Native libraries can emit diagnostics in the middle of a timing line.
    text = log.read_text(errors="replace")
    values = np.asarray(re.findall(r"e2e=([\d.]+)ms", text), dtype=float)
    if len(values) != COUNT or "=== Duplex test finished ===" not in text:
        raise RuntimeError(f"Incomplete run, {len(values)} frames. Inspect {log} and .err.")
    print(
        "Frames",
        len(values),
        "submit to decode median/p95 ms",
        np.percentile(values, [50, 95]).round(2),
    )
    responses = re.findall(r'<\|speak\|> "([^\n]*)"', text)
    print("Responses", responses)
    answer = " ".join(responses).casefold()
    print("Literal mentions", {key: key in answer for key in ("records saved", "documents")})
    print("Details", log)


def run(interval, tts, backend):
    if not MODEL.exists():
        raise RuntimeError("Run scripts/setup-omni.py first.")
    with tempfile.TemporaryDirectory(prefix="omni-fixture-", dir=BUILD) as name:
        folder = Path(name)
        fixtures(folder)
        command = [
            UPSTREAM / "build/bin/llama-omni-test-duplex",
            "-m",
            MODEL,
            "--omni",
            "--vision-backend",
            backend,
            "--ref-audio",
            folder / "reference.wav",
            "-ngl",
            "99",
            "-c",
            "8192",
            "--test",
            folder / "ui_",
            str(COUNT),
            "--stream-interval",
            str(interval),
            "-o",
            folder / "out",
        ]
        if not tts:
            command.append("--no-tts")
        log = BUILD / f"omni-stream-{backend}-{interval}-{int(tts)}.log"
        start = time.monotonic()
        with log.open("wb") as out, log.with_suffix(".err").open("wb") as err:
            result = subprocess.run(
                command,
                cwd=UPSTREAM,
                stdout=out,
                stderr=err,
                timeout=180,
                env=dict(os.environ, OMNI_SAMPLER_SEED="42"),
            )
        elapsed = time.monotonic() - start
        if result.returncode:
            raise RuntimeError(f"Model exited {result.returncode}. Inspect {log} and .err.")
        report(log)
        print("Process wall seconds", round(elapsed, 3))
        waves = list((folder / "out").rglob("wav_*.wav"))
        if tts and not waves:
            raise RuntimeError(f"No output WAVs found. Inspect {log}.")
        print("Generated WAV count", len(waves))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=1000, choices=[0, 1000])
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--backend", default="metal", choices=["metal", "coreml"])
    args = parser.parse_args()
    run(args.interval, not args.no_tts, args.backend)
