"""Streaming English voice control. Only setup-voice.sh may fetch model files."""

from __future__ import annotations

import re
from collections import deque
from difflib import SequenceMatcher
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
    PARAKEET,
    STREAMING_STT,
    get,
    missing,
    model_path,
)
from localdive.voice.stt import SherpaSTT, build_recognizer
from localdive.voice.tts import SherpaTTS, build_tts
from localdive.voice.vad import SileroVad

MODELS = STREAMING_STT, PARAKEET, FINAL_STT, DEFAULT_VAD, DEFAULT_TTS


VETO = {"stop", "cancel", "never", "don", "dont", "no", "not", "wait"}


def words(text):
    return re.findall("[a-z0-9]+", text.lower())


def distinct_interruption(partial, final, spoken):
    """Don't act on an echo, a fragment of playback, or contradictory recognition."""
    if not isinstance(spoken, str) or not spoken:
        return False
    request, output = words(final), words(spoken)
    if not request or request != words(partial):
        return False
    # A shared verb is fine only when the requested object is entirely new.
    target = (
        request[1:]
        if len(request) > 1 and request[0] in {"open", "press", "scroll", "click"}
        else request
    )
    if not set(target).isdisjoint(output):
        return False
    size = len(request)
    return all(
        SequenceMatcher(None, " ".join(request), " ".join(output[i : i + size])).ratio() < 0.72
        for i in range(len(output))
    )


class PlaybackReference:
    """Gate mic blocks matching a recent output waveform despite unknown device latency."""

    def __init__(self):
        self.recent = ()

    def remember(self, samples, rate):
        audio = np.interp(
            np.arange(0, len(samples), rate / SAMPLE_RATE), np.arange(len(samples)), samples
        ).astype(np.float32)
        self.recent = (*self.recent[-1:], (monotonic(), audio))

    def matches(self, block, at):
        power = float(block @ block)
        if power < 1e-8:
            return False
        for started, audio in self.recent:
            position = int((at - started) * SAMPLE_RATE)
            if position < 0:
                continue
            window = audio[max(0, position - int(0.7 * SAMPLE_RATE)) : position + len(block)]
            if len(window) < len(block):
                continue
            dot = np.correlate(window, block)
            cumulative = np.cumsum(np.r_[0.0, window**2], dtype=float)
            energy = cumulative[len(block) :] - cumulative[: -len(block)]
            if np.any(dot**2 > 0.80**2 * power * np.maximum(energy, 1e-7)):
                return True
        return False


class Decoder:
    """An isolated stream per utterance, with pre-roll for the start of the first word."""

    def __init__(self, on_text, on_interrupt, status):
        if missing(MODELS):
            raise RuntimeError("Voice models missing. Run scripts/setup-voice.sh and retry.")
        root = model_path(STREAMING_STT)
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_nemo_ctc(
            tokens=str(root / "tokens.txt"), model=str(next(root.glob("*.onnx")))
        )
        self.final = SherpaSTT(build_recognizer(get(PARAKEET), model_path(PARAKEET), num_threads=4))
        self.verifier = SherpaSTT(
            build_recognizer(get(FINAL_STT), model_path(FINAL_STT), num_threads=2)
        )
        self.vad = SileroVad(model_path(DEFAULT_VAD), min_speech=0.064, min_silence=0.224)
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
        tokens = set(words(text))
        if not tokens or tokens.intersection(VETO):
            return text
        result = self.final.transcribe(samples, SAMPLE_RATE).strip()
        first, second = direct(text), direct(result)
        if first and second and first != second:
            return ""
        return result

    def feed(self, block, playback=False):
        ended = self.vad.feed(block)
        if self.stream is None:
            self.history.append((block, playback))
            if not self.vad.speech_detected:
                return
            self.on_interrupt()
            self.status("Listening • Speech detected")
            self.stream = self.recognizer.create_stream()
            self.overlap = next((active for _, active in self.history if active), False)
            block = np.concatenate([x for x, _ in self.history])
        self.overlap = self.overlap or playback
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
                final = self.final.transcribe(ended[0], SAMPLE_RATE) if text else ""
                if (
                    final
                    and words(text) != words(final)
                    and not set(words(text)).intersection(VETO)
                ):
                    text = self.verifier.transcribe(ended[0], SAMPLE_RATE)
                if distinct_interruption(text, final, overlap):
                    self.on_text(final)
                else:
                    self.status("Speech interrupted. Please repeat your instruction.")
            else:
                final = self.refine(text, ended[0])
                if final:
                    self.on_text(final)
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
        self.audible = False
        self.reference = PlaybackReference()
        self.spoken = ""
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
        player = AudioPlayer()
        player.on_play = self._playback
        self.tts = SherpaTTS(synthesizer(), player=player)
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

    def _playback(self, samples, rate):
        self.spoken = self.speaking
        self.audible = True
        self.reference.remember(samples, rate)

    def _capture(self, block):
        if not self.received_audio.is_set():
            self.received_audio.set()
        try:
            at = monotonic()
            playback = self.spoken if self.audible or at < self.echo_until else False
            self.audio.put_nowait((block.copy(), playback, at))
        except Full:
            self.overflow.set()

    def _listen(self):
        try:
            while self.running.is_set():
                try:
                    block, playback, at = self.audio.get(timeout=0.1)
                except Empty:
                    continue
                if self.overflow.is_set():
                    self._interrupt()
                    self.decoder.reset()
                    self.overflow.clear()
                    self.status("Audio interrupted. Please repeat.")
                    # Suppress fragmented instructions until the next quiet interval.
                    self.spoken = True
                    self.echo_until = monotonic() + 0.6
                    while not self.audio.empty():
                        self.audio.get_nowait()
                    continue
                if playback and self.reference.matches(block, at):
                    block = np.zeros_like(block)
                self.decoder.feed(block, playback)
                if not playback and self.spoken and not self.playing and at >= self.echo_until:
                    self.reference.recent = ()
                    self.spoken = ""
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
                self.speaking = text
                self.playing = bool(text)
            if not text:
                continue
            try:
                self.tts.speak(text)
            except Exception as exc:
                self.status(f"Cannot speak. Check audio output and retry ({exc}).")
            finally:
                if self.audible:
                    self.echo_until = monotonic() + 0.65
                    self.audible = False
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
