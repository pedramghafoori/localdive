"""Optional guided microphone comparison. No display feed or desktop actions."""

import re

from localdive.voice.audio import Recorder
from localdive.voice.models import FINAL_STT, PARAKEET, WHISPER, get, missing, model_path
from localdive.voice.stt import SherpaSTT, build_recognizer

PROMPTS = ("Open Calculator", "Scroll down", "Show me what changed on my screen")
MODELS = {PARAKEET: "Parakeet", WHISPER: "Whisper", FINAL_STT: "Moonshine"}


def words(text):
    return re.findall("[a-z]+", text.casefold())


def compare(status, stop):
    if missing(MODELS):
        raise RuntimeError("Run .venv/bin/python scripts/bench-asr.py --install before voice-test.")
    status("Answer • Loading local recognizers for three phrases. Nothing will be clicked.")
    engines = {
        label: SherpaSTT(build_recognizer(get(key), model_path(key), num_threads=4))
        for key, label in MODELS.items()
    }
    scores = {name: 0 for name in engines}
    recorder = Recorder()
    for i, phrase in enumerate(PROMPTS, 1):
        if stop.is_set():
            return
        try:
            recorder.start(max_seconds=5)
            status(f"Answer • Voice check {i} of {len(PROMPTS)}. Say “{phrase}” now.")
            if stop.wait(4.5):
                return
            samples, rate = recorder.stop()
        finally:
            recorder.close()
        if not len(samples):
            raise RuntimeError("No mic input. Check the microphone and retry.")
        status("Answer • Checking the phrase locally…")
        for name, engine in engines.items():
            if stop.is_set():
                return
            scores[name] += int(words(engine.transcribe(samples, rate)) == words(phrase))
        del samples
    result = ", ".join(f"{name} {n}/{len(PROMPTS)}" for name, n in scores.items())
    status("Answer • Exact matches — " + result + ". Voice check complete. Restart Dive to listen.")
    stop.wait(6)
    return scores
