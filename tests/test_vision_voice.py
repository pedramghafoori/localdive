"""Use local models without opening a microphone or playing sound."""

import numpy as np
import pytest

pytest.importorskip("sherpa_onnx")

from localdive.vision.voice import MODELS, Decoder, Voice, missing, synthesizer  # noqa: E402
from localdive.voice.audio import BLOCK, SAMPLE_RATE  # noqa: E402


def test_queue_overflow_prevents_dispatch():
    received = []
    voice = Voice(received.append, lambda: None, lambda message: None)
    voice.running.set()
    for _ in range(20):
        voice._capture(np.zeros(BLOCK))
    assert voice.audio.qsize() == voice.audio.maxsize
    voice._dispatch("scroll down")
    assert received == []
    voice.stop()


@pytest.mark.skipif(missing(MODELS), reason="Run scripts/setup-voice.sh")
def test_local_speech_and_interruption():
    events = []
    decoder = Decoder(events.append, lambda: events.append("interrupt"), events.append)
    speech = synthesizer().generate("Please scroll down the page.")
    audio = np.array(speech.samples)
    audio = np.interp(
        np.arange(0, len(audio), speech.sample_rate / SAMPLE_RATE), np.arange(len(audio)), audio
    )
    audio = np.pad(audio, (SAMPLE_RATE // 2, SAMPLE_RATE)).astype(np.float32)
    for overlap in (False, True):
        events.clear()
        for i in range(0, len(audio), BLOCK):
            decoder.feed(audio[i : i + BLOCK], playback=overlap)
        assert events[0] == "interrupt"
        assert events.count("interrupt") == 1
        if overlap:
            assert len(events) == 2
            assert "repeat" in events[-1]
        else:
            assert any(s.startswith("Hearing") for s in events)
            assert "scroll down" in events[-1].lower()


def test_human_input_cancels_unfinished_command():
    events = []
    voice = Voice(events.append, lambda: events.append("interrupt"), events.append)
    voice.running.set()
    voice._interrupt()
    voice.silence()
    voice._dispatch("scroll up")
    voice._interrupt()
    voice._dispatch("scroll down")
    voice.stop()
    assert events == ["interrupt", "interrupt", "scroll down"]


@pytest.mark.parametrize("text", ["stop", "cancel", "don't press tab", "scroll down", "wait"])
def test_no_second_guessing_negation_or_direct_commands(text):
    decoder = Decoder.__new__(Decoder)
    assert decoder.refine(text, None) == text
