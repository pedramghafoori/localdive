import os
import signal
import subprocess
import sys
import threading
import time

import httpx
import Quartz as q

from .assistant import Assistant
from .control import Control
from .feed import Vision
from .indicator import Indicator
from .localizer import PYTHON, WEIGHTS
from .models import FAST, HOST, PLAN, URL
from .voice import Voice


def diagnostic(event):
    """Opt-in test counters only. Never persist user text, imagery or audio."""
    if os.getenv("DIVE_DIAGNOSTICS") != "1":
        return
    try:
        with open(f"build/check-{os.getpid()}.log", "a") as log:
            log.write(f"{time.monotonic():.3f} {event}\n")
    except OSError:
        print("Error • Cannot write diagnostics. Check the build folder.", flush=True)


indicator = None


def status(message):
    if indicator is not None:
        indicator.events.append(message)
    if message.startswith("Working •"):
        diagnostic("instruction")
    elif message.startswith("Answer •"):
        diagnostic("answer")
    elif message.startswith("Error"):
        reasons = {
            "Screen changed": "screen-changed",
            "Interrupted by": "interrupted",
            "planner could not": "invalid-plan",
            "Check the local models": "model",
            "not found": "no-target",
            "No answer": "no-answer",
        }
        diagnostic(
            next((f"error-{code}" for part, code in reasons.items() if part in message), "error")
        )
    elif message.startswith("Speech interrupted"):
        diagnostic("repeat")
    elif message.startswith("Listening •"):
        diagnostic("speech")
    elif message.startswith("Approve "):
        diagnostic("approval-required")
    elif message.startswith("Hearing "):
        diagnostic("partial")
    elif message.startswith("Cancelled"):
        diagnostic("cancelled")
    elif message.startswith("Checking result"):
        diagnostic("action-dispatched")
    print(" ".join(str(message).split()), flush=True)


def main():
    global indicator
    if os.getenv("DIVE_VOICE_CHECK") == "1":
        from .voice_check import compare

        stop = threading.Event()
        test_control = Control(lambda: None, stop.set)
        test_control.start()
        try:
            scores = compare(status, stop)
            if scores:
                diagnostic("scores " + " ".join(f"{k}={v}" for k, v in scores.items()))
        finally:
            test_control.stop()
        return
    indicator = Indicator()
    parent = os.getppid()
    vision = Vision(model=FAST)
    assistant = Assistant(vision, status)
    voice = assistant.voice = Voice(assistant.submit, assistant.interrupt, status)

    def human():
        assistant.interrupt()
        voice.silence()

    def disconnect():
        human()
        status("Error • Capture interrupted. Action cancelled. Reconnecting…")

    vision.on_disconnect = disconnect
    control = assistant.control = Control(
        human, assistant.stop, assistant.confirm, assistant.motion
    )
    signal.signal(signal.SIGTERM, lambda *_: assistant.shutdown.set())
    server = None
    try:
        with httpx.Client(base_url=URL, trust_env=False, timeout=2) as client:
            try:
                client.get("/api/version").raise_for_status()
            except httpx.ConnectError:
                server = subprocess.Popen(
                    ["/opt/homebrew/bin/ollama", "serve"],
                    env=dict(os.environ, OLLAMA_HOST=HOST, OLLAMA_NO_CLOUD="1"),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                for _ in range(40):
                    time.sleep(0.2)
                    if server.poll() is not None:
                        raise RuntimeError("Ollama failed to start. Check port 11439.") from None
                    try:
                        client.get("/api/version").raise_for_status()
                        break
                    except httpx.ConnectError:
                        continue
            installed = {m["name"] for m in client.get("/api/tags").json()["models"]}
            if (
                {FAST, PLAN} - installed
                or not PYTHON.exists()
                or not (WEIGHTS / "model.safetensors").exists()
            ):
                raise RuntimeError("Missing local models. Run ./dive setup and restart.")

        def warm():
            # Background preload only. Do not block the first direct command.
            try:
                httpx.post(
                    URL + "/api/generate",
                    json={"model": PLAN, "keep_alive": -1},
                    trust_env=False,
                    timeout=60,
                ).raise_for_status()
            except httpx.HTTPError:
                diagnostic("planner-preload-failed")

        threading.Thread(target=warm, daemon=True).start()
        control.start()
        vision.start()
        threading.Thread(target=assistant.worker, daemon=True).start()
        voice.start()
        diagnostic("listening")
        error = ""
        while not assistant.shutdown.is_set() and os.getppid() == parent:
            q.CFRunLoopRunInMode(q.kCFRunLoopDefaultMode, 0.04, False)
            indicator.update()
            assistant.forget_expired()
            if not voice.running.is_set():
                raise RuntimeError("Microphone stopped. Check your input device and restart.")
            if vision.done.is_set():
                raise RuntimeError(vision.error or "Capture stopped. Try restarting.")
            if error != vision.error:
                error = vision.error
                status("Error • " + error if error else "Listening")
    finally:
        assistant.stop()
        control.stop()
        vision.stop()
        voice.stop()
        if server:
            server.terminate()
        diagnostic("stopped")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        status(f"Error • {exc}")
        sys.exit(1)
