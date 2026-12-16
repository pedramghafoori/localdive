"""Registry of sherpa-onnx models and a cached download helper.

Sizes and SHA-256 values come from the GitHub release assets (the API ``digest`` field).
Urls were checked with HEAD requests. Models land in the platformdirs cache, one directory
per registry key, and nothing is downloaded without the caller asking for it.
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import httpx
from platformdirs import user_cache_dir

RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

Kind = Literal["stt", "tts", "vad", "data"]

Progress = Callable[[str, int, int | None], None]
"""Called with (key, bytes so far, total bytes or None)."""

_ARCHIVE_SUFFIX = ".tar.bz2"
_CHUNK = 64 * 1024
_PROGRESS_INTERVAL = 0.1
_TIMEOUT = httpx.Timeout(30.0, connect=15.0)


class ModelError(RuntimeError):
    """A model is unknown, unreachable, damaged or failed to unpack."""


class ChecksumError(ModelError):
    """The downloaded bytes do not match the published SHA-256."""


@dataclass(frozen=True)
class ModelInfo:
    key: str
    kind: Kind
    name: str
    url: str
    size: int
    sha256: str | None
    license: str
    languages: str = ""
    engine: str = ""
    requires: tuple[str, ...] = ()


FINAL_STT = "stt-moonshine-base-en"
STREAMING_STT = "streaming-nemo-en"

PARAKEET_EN = "stt-parakeet-v2"
PARAKEET = "stt-parakeet-v3"
WHISPER = "stt-whisper-turbo"

_MODELS = (
    ModelInfo(
        key=PARAKEET_EN,
        kind="stt",
        name="NVIDIA Parakeet TDT 0.6B v2, int8",
        url=f"{RELEASE}/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
        size=482_440_461,
        sha256="6fc4426b54aa549a0019b8a75b8dea59164e71790a37ac56a045ad57f915f714",
        license="CC BY 4.0, NVIDIA",
        languages="en",
        engine="parakeet",
    ),
    ModelInfo(
        key=PARAKEET,
        kind="stt",
        name="NVIDIA Parakeet TDT 0.6B v3, int8",
        url=f"{RELEASE}/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
        size=488_251_891,
        sha256="a2bc508667e1016024d4a335627c1f3d866a0b9e70a2279fed299b18e756e3d1",
        license="CC BY 4.0, NVIDIA",
        languages="en",
        engine="parakeet",
    ),
    ModelInfo(
        key=WHISPER,
        kind="stt",
        name="Whisper large-v3-turbo, int8",
        url=f"{RELEASE}/asr-models/sherpa-onnx-whisper-turbo.tar.bz2",
        size=563_790_207,
        sha256="b11acbbcd660b44a8e0df33724feb5aaa709cf65668f2823d59f656312544f22",
        license="MIT",
        languages="en",
        engine="whisper_turbo",
    ),
    ModelInfo(
        key=FINAL_STT,
        kind="stt",
        name="Moonshine base, English, quantized",
        url=f"{RELEASE}/asr-models/sherpa-onnx-moonshine-base-en-quantized-2026-02-27.tar.bz2",
        size=111_266_225,
        sha256="43232c1d13013d37317163baec3135bd771a186a4356f28c889bab453bb0e891",
        license="MIT",
        languages="en",
        engine="moonshine_v2",
    ),
    ModelInfo(
        key=STREAMING_STT,
        kind="stt",
        name="NeMo streaming FastConformer CTC, English, 80 ms, int8",
        url=f"{RELEASE}/asr-models/"
        "sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-80ms-int8.tar.bz2",
        size=99_459_493,
        sha256="479759fbd5c69c909e7175d7773105a1bfabf82fa533de68c546c89d85f234e8",
        license="See NVIDIA's FastConformer streaming model card",
        languages="en",
        engine="nemo_streaming_ctc",
    ),
    ModelInfo(
        key="stt-moonshine-tiny-en",
        kind="stt",
        name="Moonshine tiny, English, quantized",
        url=f"{RELEASE}/asr-models/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2",
        size=29_858_559,
        sha256="9ec31b342d8fa3240c3b81b8f82e1cf7e3ac467c93ca5a999b741d5887164f8d",
        license="MIT",
        languages="en",
        engine="moonshine_v2",
    ),
    ModelInfo(
        key="stt-sense-voice",
        kind="stt",
        name="SenseVoice small, Chinese, English, Japanese, Korean and Cantonese, int8",
        url=f"{RELEASE}/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
        size=163_002_883,
        sha256="7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e",
        license="Custom, see the FunAudioLLM/SenseVoiceSmall model card",
        languages="zh en ja ko yue",
        engine="sense_voice",
    ),
    ModelInfo(
        key="tts-kokoro-en",
        kind="tts",
        name="Kokoro v0.19, English, int8, 11 voices",
        url=f"{RELEASE}/tts-models/kokoro-int8-en-v0_19.tar.bz2",
        size=103_248_205,
        sha256="c9f0dd393615805b0bab050c340834d5e684e732aec91c0e860cd30e982c08bd",
        license="Apache-2.0",
        languages="en",
        engine="kokoro",
        requires=("lexicon-en-us", "tn-en"),
    ),
    ModelInfo(
        key="tts-piper-amy",
        kind="tts",
        name="Piper amy, English, low quality, int8",
        url=f"{RELEASE}/tts-models/vits-piper-en_US-amy-low-int8.tar.bz2",
        size=21_099_246,
        sha256="93070ac9fadf512e56c46bdd0c5d2ce96b424fdc4e683d560167410bd2c4df7d",
        license="MIT for the piper-voices package, see the model card for the dataset",
        languages="en",
        engine="vits",
        requires=("lexicon-en-us", "tn-en"),
    ),
    ModelInfo(
        key="vad-silero",
        kind="vad",
        name="Silero VAD",
        url=f"{RELEASE}/asr-models/silero_vad.onnx",
        size=643_854,
        sha256="9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
        license="MIT",
    ),
    ModelInfo(
        key="lexicon-en-us",
        kind="data",
        name="English lexicon, text frontend for the TTS models",
        url=f"{RELEASE}/tts-models/lexicon-en-us.txt",
        size=6_305_773,
        sha256="8b67ae549a465eee78f92ecb74644ad90c3c58ce65f19c68baf85878a10ef73a",
        license="Not stated, built from CMUDict and en_list according to the file header",
        languages="en",
    ),
    ModelInfo(
        key="tn-en",
        kind="data",
        name="English text normalisation rules",
        url=f"{RELEASE}/tts-models/english-tn.tar.bz2",
        size=359_717,
        sha256="d8155f6f4ce83840b740061691594beff9d2d6513e254c727022152457b8d3d0",
        license="Apache-2.0",
        languages="en",
    ),
)

MODELS: dict[str, ModelInfo] = {info.key: info for info in _MODELS}

DEFAULT_STT = "stt-moonshine-tiny-en"
DEFAULT_STT_MULTILINGUAL = "stt-sense-voice"
DEFAULT_TTS = "tts-kokoro-en"
DEFAULT_TTS_LIGHT = "tts-piper-amy"
DEFAULT_VAD = "vad-silero"

_lock = threading.RLock()


def get(key: str) -> ModelInfo:
    try:
        return MODELS[key]
    except KeyError as exc:
        raise ModelError(f"unknown model {key!r}") from exc


def cache_root() -> Path:
    return Path(user_cache_dir("localdive")) / "models"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB"):
        if size < 1024:
            return f"{size:.0f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _file_name(url: str) -> str:
    name = Path(urlparse(url).path).name
    if not name:
        raise ModelError(f"cannot derive a file name from {url}")
    return name


def _is_archive(info: ModelInfo) -> bool:
    return info.url.endswith(_ARCHIVE_SUFFIX)


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


def _recorded_digest(path: Path) -> str | None:
    marker = _sidecar(path)
    if not marker.is_file():
        return None
    return marker.read_text(encoding="utf-8").strip() or None


def _single_child(dest: Path) -> Path:
    entries = [p for p in dest.iterdir() if p.name != ".complete"]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return dest


def _digest_matches(info: ModelInfo, recorded: str | None) -> bool:
    if recorded is None:
        return False
    return info.sha256 is None or recorded == info.sha256


def model_path(key: str, *, cache: Path | None = None) -> Path | None:
    """Where an installed model lives, or None when it is not installed."""
    info = get(key)
    root = Path(cache) if cache is not None else cache_root()
    if _is_archive(info):
        dest = root / info.key
        marker = dest / ".complete"
        if not marker.is_file():
            return None
        recorded = marker.read_text(encoding="utf-8").strip()
        if not _digest_matches(info, recorded):
            return None
        return _single_child(dest)
    file = root / "downloads" / _file_name(info.url)
    if not file.is_file() or not _digest_matches(info, _recorded_digest(file)):
        return None
    return file


def missing(keys: Iterable[str], *, cache: Path | None = None) -> list[ModelInfo]:
    """Registry entries that ``keys`` need and that are not installed yet, requirements first."""
    pending: list[ModelInfo] = []

    def visit(key: str) -> None:
        info = get(key)
        for dep in info.requires:
            visit(dep)
        if model_path(key, cache=cache) is None and info not in pending:
            pending.append(info)

    for key in keys:
        visit(key)
    return pending


def ensure_model(
    key: str,
    *,
    cache: Path | None = None,
    progress: Progress | None = None,
    client: httpx.Client | None = None,
) -> Path:
    """Install one model and what it requires, then return the path to its files."""
    return ensure_models([key], cache=cache, progress=progress, client=client)[key]


def ensure_models(
    keys: Iterable[str],
    *,
    cache: Path | None = None,
    progress: Progress | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Path]:
    """Install the models and their requirements, return the path of each one by key."""
    wanted = list(keys)
    root = Path(cache) if cache is not None else cache_root()
    with _lock:
        if client is None:
            with httpx.Client(
                follow_redirects=True,
                timeout=_TIMEOUT,
                headers={"User-Agent": "localdive-models"},
            ) as owned:
                return ensure_models(keys, cache=root, progress=progress, client=owned)
        for info in missing(wanted, cache=root):
            _install(info, root, progress, client)
        resolved = list(dict.fromkeys(k for key in wanted for k in (*get(key).requires, key)))
        return {key: _installed(key, root) for key in resolved}


def _installed(key: str, root: Path) -> Path:
    path = model_path(key, cache=root)
    if path is None:
        raise ModelError(f"{key} is still missing after installation")
    return path


def _install(info: ModelInfo, root: Path, progress: Progress | None, client: httpx.Client) -> None:
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    archive = downloads / _file_name(info.url)
    _download(info, archive, client, progress)
    if not _is_archive(info):
        return

    dest = root / info.key
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    try:
        _extract(archive, dest)
        (dest / ".complete").write_text(_recorded_digest(archive) or "", encoding="utf-8")
    finally:
        archive.unlink(missing_ok=True)


def _download(
    info: ModelInfo, archive: Path, client: httpx.Client, progress: Progress | None
) -> None:
    if archive.is_file():
        current = sha256_file(archive)
        if _digest_matches(info, current) or (
            info.sha256 is None and _recorded_digest(archive) == current
        ):
            _sidecar(archive).write_text(current, encoding="utf-8")
            return
        archive.unlink()

    partial = archive.with_name(archive.name + ".part")
    offset = partial.stat().st_size if partial.is_file() else 0
    if info.sha256 is not None and offset > 0 and offset == info.size:
        # Every byte is on disk, only the final rename is missing.
        if sha256_file(partial) == info.sha256:
            partial.replace(archive)
            _sidecar(archive).write_text(info.sha256, encoding="utf-8")
            return
        partial.unlink()
        offset = 0

    digest = hashlib.sha256()
    if offset:
        with partial.open("rb") as fh:
            for chunk in iter(lambda: fh.read(_CHUNK), b""):
                digest.update(chunk)

    headers = {"Range": f"bytes={offset}-"} if offset else {}
    total: int | None = None
    try:
        with client.stream("GET", info.url, headers=headers) as response:
            response.raise_for_status()
            if response.status_code == 200:
                offset = 0
                digest = hashlib.sha256()
            elif response.status_code != 206:
                raise ModelError(f"unexpected status {response.status_code} for {info.url}")
            received = offset
            length = response.headers.get("Content-Length")
            total = offset + int(length) if length is not None else None
            if offset == 0 and length is not None and int(length) != info.size:
                raise ModelError(
                    f"{info.key}: server offers {length} bytes, registry expects {info.size}"
                )
            if progress is not None:
                progress(info.key, offset, total)
            last = time.monotonic()
            with partial.open("ab" if offset else "wb") as fh:
                for chunk in response.iter_bytes(_CHUNK):
                    fh.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
                    now = time.monotonic()
                    if progress is not None and now - last >= _PROGRESS_INTERVAL:
                        progress(info.key, received, total)
                        last = now
    except httpx.HTTPError as exc:
        raise ModelError(f"download failed for {info.key}: {exc}") from exc

    if info.sha256 is not None and digest.hexdigest() != info.sha256:
        partial.unlink(missing_ok=True)
        raise ChecksumError(f"{info.key}: SHA-256 mismatch for {info.url}")
    size = partial.stat().st_size
    if total is not None and size != total:
        raise ModelError(f"{info.key}: download ended early ({size} of {total} bytes)")
    partial.replace(archive)
    _sidecar(archive).write_text(digest.hexdigest(), encoding="utf-8")
    if progress is not None:
        progress(info.key, received, total)


def _extract(archive: Path, dest: Path) -> None:
    with tarfile.open(archive, "r:bz2") as tar:
        members = []
        for member in tar.getmembers():
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise ModelError(f"{archive.name}: unsafe path {member.name!r}")
            if not (member.isfile() or member.isdir()):
                raise ModelError(f"{archive.name}: unsupported entry type {member.name!r}")
            members.append(member)
        try:
            tar.extractall(dest, members=members, filter="data")
        except TypeError:
            # Python 3.10 before 3.10.12 has no filter argument. Members were checked above.
            tar.extractall(dest, members=members)
