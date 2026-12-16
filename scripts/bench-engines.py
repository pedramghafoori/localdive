"""Identical rendered button tasks, native MLX vs two locally installed Ollama models."""

import contextlib
import json
import os
import runpy
import statistics
import subprocess
import time
from pathlib import Path

from localdive.perception.screen import png_base64
from localdive.vision.assistant import infer
from localdive.vision.localizer import PYTHON, ROOT
from localdive.vision.models import FAST, PLAN

fixture = runpy.run_path(str(Path(__file__).with_name("bench-ground.py")))["fixture"]
rules = (
    'Identify the requested button. Return exactly {"kind":"click","target":"exact label"} in JSON.'
)
for model in (FAST, PLAN, "mlx"):
    if model == "mlx":
        worker = subprocess.Popen(
            [PYTHON, "-u", ROOT / "scripts/mlx-ground.py", ROOT / "build/qwen-mlx"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
        )
    times = []
    hits = 0
    try:
        for i in range(11):
            frame, _, _ = fixture(i)
            label = "Cancel" if i % 2 else "Continue"
            prompt = rules + " Select " + label
            start = time.monotonic()
            if model == "mlx":
                worker.stdin.write(json.dumps([prompt, png_base64(frame.image)]) + "\n")
                worker.stdin.flush()
                reply = json.loads(worker.stdout.readline())
            else:
                reply = infer(model, prompt, frame.image, "You are a GUI assistant.")
            ms = 1000 * (time.monotonic() - start)
            if i == 0:
                print(model, "first", round(ms), flush=True)
                continue
            times.append(ms)
            with contextlib.suppress(ValueError):
                hits += json.loads(
                    reply.strip().removeprefix("```json").removesuffix("```")
                ) == dict(kind="click", target=label)
        print(
            model,
            "hits",
            hits,
            "median/p95 ms",
            round(statistics.median(times)),
            round(max(times)),
            flush=True,
        )
    finally:
        if model == "mlx":
            worker.stdin.close()
            worker.wait(timeout=10)
