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
        assert events.pop(1) == "Listening • Speech detected"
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


@pytest.mark.parametrize("text", ["stop", "cancel", "don't press tab", "never do that", "wait"])
def test_no_second_guessing_negation_or_stop(text):
    decoder = Decoder.__new__(Decoder)
    assert decoder.refine(text, None) == text


def test_no_listening_indicator_without_audio(monkeypatch):
    from unittest.mock import Mock

    from localdive.vision import voice

    messages = []
    instance = Voice(Mock(), Mock(), messages.append)
    instance.recorder = Mock()
    monkeypatch.setattr(voice, "Decoder", Mock())
    monkeypatch.setattr(voice, "synthesizer", Mock())
    monkeypatch.setattr(voice, "SherpaTTS", Mock())
    monkeypatch.setattr(instance.received_audio, "wait", lambda timeout: False)
    with pytest.raises(RuntimeError, match="No microphone"):
        instance.start()
    instance.recorder.close.assert_called_once()
    assert "Listening" not in messages


def test_diagnostics_omit_transcripts(tmp_path, monkeypatch):
    pytest.importorskip("Quartz")
    from localdive.vision.__main__ import status

    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "build"
    directory.mkdir()
    monkeypatch.delenv("DIVE_DIAGNOSTICS", raising=False)
    status("Hearing private phrase")
    assert not list(directory.iterdir())
    monkeypatch.setenv("DIVE_DIAGNOSTICS", "1")
    status("Hearing private phrase")
    status("Working • private phrase")
    status("Answer • private phrase")
    data = next(directory.iterdir()).read_text()
    assert "private" not in data
    assert [row.split()[1] for row in data.splitlines()] == ["partial", "instruction", "answer"]


def test_conflicting_direct_commands_are_discarded():
    from unittest.mock import Mock

    decoder = Decoder.__new__(Decoder)
    decoder.final = Mock()
    decoder.final.transcribe.return_value = "Scroll up."
    assert not decoder.refine("scroll down", None)


def test_interruption_requires_distinct_agreed_words():
    from localdive.vision.voice import distinct_interruption

    assert distinct_interruption("scroll down", "Scroll down.", "Here is a file.")
    assert not distinct_interruption("scroll down", "Scroll down.", "I can scroll down.")
    assert not distinct_interruption("scroll down", "Scroll up.", "Here is a file.")
    assert not distinct_interruption("open", "Open.", True)


def test_delayed_playback_echo_gated_and_new_speech_kept():
    from localdive.vision.voice import PlaybackReference

    rng = np.random.default_rng(42)
    audio = rng.standard_normal(16000).astype(np.float32)
    reference = PlaybackReference()
    reference.remember(audio, SAMPLE_RATE)
    at = reference.recent[0][0] + 0.75
    assert reference.matches(audio[8000 : 8000 + BLOCK] * 0.02, at)
    assert not reference.matches(rng.standard_normal(BLOCK).astype(np.float32), at)
