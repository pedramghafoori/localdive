"""Offline speech recognition through sherpa-onnx."""

from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import sherpa_onnx

from localdive.voice.models import DEFAULT_STT, ModelInfo, Progress, ensure_model, get

SAMPLE_RATE = 16_000


class STTError(RuntimeError):
    """A recognizer could not be built or decoding failed."""


def _pick(model_dir: Path, pattern: str) -> Path:
    matches = sorted(p for p in model_dir.glob(pattern) if p.is_file())
    if not matches:
        raise STTError(f"{model_dir}: no file matches {pattern}")
    quantized = [p for p in matches if ".int8." in p.name]
    return (quantized or matches)[0]


def build_recognizer(info: ModelInfo, model_dir: Path, *, num_threads: int = 1) -> object:
    """Create the sherpa-onnx recognizer for a registry entry."""
    if info.engine == "parakeet":
        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(_pick(model_dir, "encoder*.onnx")),
            decoder=str(_pick(model_dir, "decoder*.onnx")),
            joiner=str(_pick(model_dir, "joiner*.onnx")),
            tokens=str(_pick(model_dir, "tokens.txt")),
            model_type="nemo_transducer",
            num_threads=num_threads,
        )
    if info.engine == "whisper_turbo":
        return sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(_pick(model_dir, "*encoder*.onnx")),
            decoder=str(_pick(model_dir, "*decoder*.onnx")),
            tokens=str(_pick(model_dir, "*tokens.txt")),
            language="en",
            num_threads=num_threads,
        )
    if info.engine not in ("moonshine_v2", "moonshine", "sense_voice"):
        raise STTError(f"{info.key}: unknown STT engine {info.engine!r}")
    tokens = str(_pick(model_dir, "tokens.txt"))
    if info.engine == "moonshine_v2":
        loader = getattr(sherpa_onnx.OfflineRecognizer, "from_moonshine_v2", None)
        if loader is None:
            raise STTError(
                f"{info.key} needs sherpa-onnx 1.13 or newer, run pip install -U sherpa-onnx"
            )
        return loader(
            encoder=str(_pick(model_dir, "encoder_model.*")),
            decoder=str(_pick(model_dir, "decoder_model_merged.*")),
            tokens=tokens,
            num_threads=num_threads,
        )
    if info.engine == "moonshine":
        return sherpa_onnx.OfflineRecognizer.from_moonshine(
            preprocessor=str(_pick(model_dir, "preprocess*.onnx")),
            encoder=str(_pick(model_dir, "encode*.onnx")),
            uncached_decoder=str(_pick(model_dir, "uncached_decode*.onnx")),
            cached_decoder=str(_pick(model_dir, "cached_decode*.onnx")),
            tokens=tokens,
            num_threads=num_threads,
        )
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(_pick(model_dir, "model*.onnx")),
        tokens=tokens,
        num_threads=num_threads,
        language="auto",
        use_itn=True,
    )


class SherpaSTT:
    """Implements the STT protocol on top of a sherpa-onnx OfflineRecognizer."""

    def __init__(self, recognizer: object, sample_rate: int = SAMPLE_RATE) -> None:
        self._recognizer = recognizer
        self.sample_rate = sample_rate

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return ""
        try:
            stream = self._recognizer.create_stream()  # type: ignore[attr-defined]
            stream.accept_waveform(sample_rate, samples)
            self._recognizer.decode_stream(stream)  # type: ignore[attr-defined]
            return str(getattr(stream.result, "text", "") or "").strip()
        except Exception as exc:
            raise STTError(f"transcription failed: {exc}") from exc


def load_stt(
    key: str = DEFAULT_STT,
    *,
    cache: Path | None = None,
    num_threads: int = 1,
    progress: Progress | None = None,
    client: httpx.Client | None = None,
) -> SherpaSTT:
    """Download (when needed), load and return a recognizer from the registry."""
    info = get(key)
    if info.kind != "stt":
        raise STTError(f"{key} is a {info.kind} model, expected stt")
    model_dir = ensure_model(key, cache=cache, progress=progress, client=client)
    return SherpaSTT(build_recognizer(info, model_dir, num_threads=num_threads))
