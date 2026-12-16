"""Keep MLX in an isolated interpreter. Pipes contain only in-memory requests."""

import atexit
import json
import os
import selectors
import subprocess
import time
from pathlib import Path

from localdive.perception.screen import png_base64

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = ROOT / "build/deixis"
PYTHON = ROOT / "build/mlx/bin/python"
_worker = None


@atexit.register
def close():
    global _worker
    if _worker and _worker.poll() is None:
        _worker.stdin.close()
        try:
            _worker.wait(timeout=2)
        except subprocess.TimeoutExpired:
            _worker.kill()
            _worker.wait()
    _worker = None


def locate(prompt, image, cancel=None):
    global _worker
    if _worker is None or _worker.poll() is not None:
        _worker = subprocess.Popen(
            [PYTHON, "-u", ROOT / "scripts/mlx-ground.py", WEIGHTS],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=dict(
                os.environ,
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                HF_HUB_DISABLE_TELEMETRY="1",
                TOKENIZERS_PARALLELISM="false",
            ),
        )
    try:
        _worker.stdin.write(json.dumps([prompt, png_base64(image)]).encode() + b"\n")
        _worker.stdin.flush()
        with selectors.DefaultSelector() as selector:
            selector.register(_worker.stdout, selectors.EVENT_READ)
            deadline = time.monotonic() + 60
            while not selector.select(0.025):
                if cancel and cancel.is_set():
                    _worker.kill()
                    raise InterruptedError("Targeting interrupted")
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "Visual targeting timed out. Try naming an accessible control."
                    )
            line = _worker.stdout.readline()
            if not line:
                raise RuntimeError("MLX unavailable. Run ./dive setup and retry.")
            return json.loads(line)
    except Exception:
        close()
        raise
