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
from .localizer import PYTHON, WEIGHTS
from .models import FAST, HOST, PLAN, URL
from .voice import Voice


def status(message):
    print(" ".join(str(message).split()), flush=True)


def main():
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
    control = assistant.control = Control(human, assistant.stop, assistant.confirm)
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
        control.start()
        vision.start()
        threading.Thread(target=assistant.worker, daemon=True).start()
        voice.start()
        error = ""
        while not assistant.shutdown.is_set() and os.getppid() == parent:
            q.CFRunLoopRunInMode(q.kCFRunLoopDefaultMode, 0.04, False)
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


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        status(f"Error • {exc}")
        sys.exit(1)
