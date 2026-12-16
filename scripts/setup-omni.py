"""Fetch the pinned MiniCPM-o 4.5 full-duplex GGUF bundle for offline benchmarking."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "build/omni-model"
MODEL = "openbmb/MiniCPM-o-4_5-gguf"
REV = "47eeee5b877167846601d816a192f9a2ee62fc25"
CHUNK = 96 * 1024**2


def matches(path, info):
    if path.is_file() and path.stat().st_size == info["size"]:
        if "lfs" not in info:
            blob = b"blob " + str(info["size"]).encode() + b"\0" + path.read_bytes()
            return hashlib.sha1(blob).hexdigest() == info["blobId"]
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest() == info["lfs"]["sha256"]
    return False


def fetch(job):
    path, start, end = job
    target = path.with_suffix(f".part-{start}")
    if target.exists() and target.stat().st_size == end - start:
        return
    url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{path.relative_to(ROOT)}"
    subprocess.run(
        ["curl", "-fsSL", "--retry", "5", "-r", f"{start}-{end - 1}", "-o", target, url], check=True
    )
    if target.stat().st_size != end - start:
        raise ValueError(f"Unexpected size for {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coreml", action="store_true")
    args = parser.parse_args()
    url = f"https://huggingface.co/api/models/{MODEL}/revision/{REV}?blobs=true"
    manifest = json.loads(subprocess.check_output(["curl", "-fsSL", url]))
    jobs = []
    todo = {}
    for info in manifest["siblings"]:
        name = info["rfilename"]
        gguf = name.endswith(".gguf") and ("/" in name or "Q4_K_M" in name)
        if not gguf and not (args.coreml and name.startswith("vision/coreml_")):
            continue
        path = ROOT / name
        path.parent.mkdir(exist_ok=True, parents=True)
        if matches(path, info):
            continue
        todo[path] = info
        size = info["size"]
        jobs.extend((path, start, min(start + CHUNK, size)) for start in range(0, size, CHUNK))
    with ThreadPoolExecutor(14) as pool:
        list(pool.map(fetch, jobs))
    for path, info in todo.items():
        parts = [path.with_suffix(f".part-{start}") for start in range(0, info["size"], CHUNK)]
        with path.with_suffix(".joining").open("wb") as out:
            for part in parts:
                out.write(part.read_bytes())
        if not matches(path.with_suffix(".joining"), info):
            raise ValueError(f"Failed checksum for {path}")
        path.with_suffix(".joining").replace(path)
        for part in parts:
            part.unlink()
        print("Verified", path.name, flush=True)
