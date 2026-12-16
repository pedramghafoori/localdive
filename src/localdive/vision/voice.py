"""Streaming English voice control. Only setup-voice.sh may fetch model files."""

from __future__ import annotations

from collections import deque
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread, current_thread
from time import monotonic

import numpy as np
import sherpa_onnx

from localdive.vision.assistant import direct
from localdive.voice.audio import SAMPLE_RATE, AudioPlayer, Recorder
from localdive.voice.models import (
    DEFAULT_TTS,
    DEFAULT_VAD,
    FINAL_STT,
    STREAMING_STT,
    get,
    missing,
    model_path,
)
from localdive.voice.stt import SherpaSTT, build_recognizer
from localdive.voice.tts import SherpaTTS, build_tts
from localdive.voice.vad import SileroVad

MODELS = STREAMING_STT, FINAL_STT, DEFAULT_VAD, DEFAULT_TTS


class Decoder:
    """An isolated stream per utterance, with pre-roll for the start of the first word."""

    def __init__(self, on_text, on_interrupt, status):
        if missing(MODELS):
            raise RuntimeError("Voice models missing. Run scripts/setup-voice.sh and retry.")
        root = model_path(STREAMING_STT)
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_nemo_ctc(
            tokens=str(root / "tokens.txt"), model=str(next(root.glob("*.onnx")))
        )
        self.final = SherpaSTT(
            build_recognizer(get(FINAL_STT), model_path(FINAL_STT), num_threads=2)
        )
        self.vad = SileroVad(model_path(DEFAULT_VAD), min_speech=0.064, min_silence=0.32)
        self.on_text, self.on_interrupt, self.status = on_text, on_interrupt, status
        self.history = deque(maxlen=10)
        self.reset()

    def reset(self):
        self.vad.reset()
        self.history.clear()
        self.stream = None
        self.partial = ""
        self.overlap = False

    def refine(self, text, samples):
        """Resolve uncertain phrases from the VAD segment, never by fuzzy action matching."""
        words = text.lower().strip(" .!?").split()
        if (
            not words
            or direct(text)
            or set(words).intersection(
                {"stop", "cancel", "never", "don't", "dont", "no", "not", "wait"}
            )
        ):
            return text
        return self.final.transcribe(samples, SAMPLE_RATE).strip() or text

    def feed(self, block, playback=False):
        ended = self.vad.feed(block)
        if self.stream is None:
            self.history.append((block, playback))
            if not self.vad.speech_detected:
                return
            self.on_interrupt()
            self.stream = self.recognizer.create_stream()
            self.overlap = any(active for _, active in self.history)
            block = np.concatenate([x for x, _ in self.history])
        self.overlap |= playback
        self.stream.accept_waveform(SAMPLE_RATE, block)
        if ended:
            self.stream.accept_waveform(SAMPLE_RATE, np.zeros(4800, dtype=np.float32))
            self.stream.input_finished()
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        text = self.recognizer.get_result(self.stream).strip()
        if ended:
            overlap = self.overlap
            self.reset()
            if overlap:
                self.status("Speech interrupted. Please repeat your instruction.")
            elif text:
                self.on_text(self.refine(text, ended[0]))
            else:
                self.status("Didn't catch that. Please repeat.")
        elif text and text != self.partial and not self.overlap:
            self.partial = text
            self.status(f"Hearing {text}")


def synthesizer():
    return build_tts(
        get(DEFAULT_TTS),
        model_path(DEFAULT_TTS),
        lexicon=model_path("lexicon-en-us"),
        text_normalisation=model_path("tn-en") / "english_tn.fst",
        num_threads=2,
    )


class Voice:
    def __init__(self, on_text, on_interrupt, status):
        self.on_text, self.on_interrupt, self.status = on_text, on_interrupt, status
        self.recorder = Recorder()
        self.recorder.on_chunk = self._capture
        self.running = Event()
        self.audio = Queue(maxsize=12)
        self.overflow = Event()
        self.replies = deque(maxlen=1)
        self.lock = Lock()
        self.wake = Event()
        self.playing = False
        self.echo_until = 0.0
        self.threads = []
        self.cancelled = Event()
        self.tts = None
        self.received_audio = Event()

    def start(self):
        if self.running.is_set():
            return
        self.status("Loading local voice models…")
        self.decoder = Decoder(self._dispatch, self._interrupt, self.status)
        self.tts = SherpaTTS(synthesizer(), player=AudioPlayer())
        self.audio = Queue(maxsize=12)
        self.overflow.clear()
        self.received_audio.clear()
        try:
            self.recorder.open()
            if not self.received_audio.wait(3):
                raise RuntimeError("No microphone buffers received.")
        except Exception as exc:
            self.recorder.close()
            raise RuntimeError(f"Check microphone access and retry ({exc}).") from exc
        self.running.set()
        self.threads = [Thread(target=f, daemon=True) for f in (self._listen, self._speak)]
        for thread in self.threads:
            thread.start()
        self.status("Listening")

    def _capture(self, block):
        if not self.received_audio.is_set():
            self.received_audio.set()
        try:
            self.audio.put_nowait((block.copy(), self.playing or monotonic() < self.echo_until))
        except Full:
            self.overflow.set()

    def _listen(self):
        try:
            while self.running.is_set():
                try:
                    block, playback = self.audio.get(timeout=0.1)
                except Empty:
                    continue
                if self.overflow.is_set():
                    self._interrupt()
                    self.decoder.reset()
                    self.overflow.clear()
                    self.status("Audio interrupted. Please repeat.")
                    # Suppress fragmented instructions until the next quiet interval.
                    self.echo_until = monotonic() + 0.6
                    while not self.audio.empty():
                        self.audio.get_nowait()
                    continue
                self.decoder.feed(block, playback)
        except Exception as exc:
            self.stop()
            self.status(f"Voice stopped. Restart to retry ({exc}).")

    def _dispatch(self, text):
        if self.running.is_set() and not self.overflow.is_set() and not self.cancelled.is_set():
            self.on_text(text)

    def _interrupt(self):
        self.cancelled.clear()
        self._stop_speaker()
        self.on_interrupt()

    def _speak(self):
        while self.running.is_set():
            self.wake.wait()
            with self.lock:
                self.wake.clear()
                text = self.replies.pop() if self.replies else None
                self.playing = bool(text)
            if not text:
                continue
            try:
                self.tts.speak(text)
            except Exception as exc:
                self.status(f"Cannot speak. Check audio output and retry ({exc}).")
            finally:
                self.echo_until = monotonic() + 0.35
                self.playing = False

    def say(self, text):
        if self.running.is_set():
            with self.lock:
                self.replies.append(text[:600])
                self.wake.set()

    def silence(self):
        self.cancelled.set()
        self._stop_speaker()

    def _stop_speaker(self):
        with self.lock:
            self.replies.clear()
            if self.tts:
                self.tts.stop()

    def stop(self):
        self.running.clear()
        self.silence()
        self.wake.set()
        self.recorder.close()
        for thread in self.threads:
            if thread is not current_thread():
                thread.join(timeout=2)
