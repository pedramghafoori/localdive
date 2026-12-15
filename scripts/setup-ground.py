"""Install Deixis-4B from a pinned snapshot. Only run during setup."""

import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "build/deixis"
root.mkdir(parents=True, exist_ok=True)
base = "https://huggingface.co/eschatialabs/Deixis-4B/resolve/b7d50824ac8741487c16236105d21de340675001/"
size = 9078620536
digest = "75fbf632b79cb2dd50c623e127c181f38ae26fc6108913cad353ca532772cd28"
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
        "generation_config.json",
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
            raise ValueError("Deixis checksum failed")
        temp.replace(model)
        for path in paths:
            path.unlink()
    print("Deixis weights verified.")
