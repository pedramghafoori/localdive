"""Install Deixis-4B from a pinned snapshot. Only run during setup."""

import hashlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "build/deixis"

base = "https://huggingface.co/eschatialabs/Deixis-4B/resolve/b7d50824ac8741487c16236105d21de340675001/"
size = 9078620536
digest = "75fbf632b79cb2dd50c623e127c181f38ae26fc6108913cad353ca532772cd28"
extra = ["generation_config.json"]
if "--compare" in sys.argv:
    root = root.with_name("qwen-mlx")
    base = "https://huggingface.co/mlx-community/Qwen3.5-4B-4bit/resolve/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c/"
    size = 3034300695
    digest = "5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db"
    extra = [
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "vocab.json",
        "model.safetensors.index.json",
    ]
root.mkdir(parents=True, exist_ok=True)
model = root / "model.safetensors"
chunk = 128 * 1024**2


def fetch(name, path, *args):
    subprocess.run(
        ["curl", "-fsSL", "--retry", "5", *args, "-o", str(path), base + name], check=True
    )


def part(start):
    end = min(start + chunk, size)
    path = root / f"part-{start}"
    if not path.exists() or path.stat().st_size != end - start:
        fetch(model.name, path, "-r", f"{start}-{end - 1}")
    if path.stat().st_size != end - start:
        raise ValueError("Unexpected model chunk size. Retry setup.")
    return path


def verified(path):
    if not path.exists() or path.stat().st_size != size:
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == digest


if __name__ == "__main__":
    for name in (
        "chat_template.jinja",
        "config.json",
        *extra,
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        if not (root / name).exists():
            fetch(name, root / name)
    if not verified(model):
        with ThreadPoolExecutor(12) as pool:
            paths = list(pool.map(part, range(0, size, chunk)))
        temp = root / "joining"
        with temp.open("wb") as file:
            for path in paths:
                file.write(path.read_bytes())
        if not verified(temp):
            raise ValueError("Model checksum failed")
        temp.replace(model)
        for path in paths:
            path.unlink()
    print(root.name, "weights verified.")
