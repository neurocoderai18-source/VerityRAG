"""Download public inputs only. Run in the repository root."""

from pathlib import Path
import hashlib
import json
import urllib.request
import time

ROOT = Path(".local")
ROOT.mkdir(exist_ok=True)
MODELS = {
    "embed": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    ),
    "rank": (
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    ),
    "qwen": (
        "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "9217f5db79a29953eb74d5343926648285ec7e67",
    ),
}


def fetch(url, path, sha=None):
    if path.exists() and (
        not sha or hashlib.sha256(path.read_bytes()).hexdigest() == sha
    ):
        return
    print(path, flush=True)
    temp = path.with_suffix(".part")
    for i in range(4):
        try:
            urllib.request.urlretrieve(url, temp)
            if sha and hashlib.sha256(temp.read_bytes()).hexdigest() != sha:
                raise ValueError("Checksum mismatch")
            temp.replace(path)
            return
        except OSError:
            if i == 3:
                raise
            time.sleep(2**i)


def models(names):
    for name in names:
        repo, rev = MODELS[name]
        base = f"https://huggingface.co/{repo}/resolve/{rev}/"
        files = (
            {"gguf": "qwen2.5-0.5b-instruct-q4_k_m.gguf"}
            if name == "qwen"
            else {"json": "tokenizer.json", "onnx": "onnx/model_quint8_avx2.onnx"}
        )
        with urllib.request.urlopen(
            f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
        ) as response:
            hashes = {
                x["rfilename"]: x.get("lfs", {}).get("sha256")
                for x in json.load(response)["siblings"]
            }
        for ext, file in files.items():
            fetch(base + file, ROOT / f"{name}.{ext}", hashes[file])


if __name__ == "__main__":
    import sys

    models(sys.argv[1:] or MODELS)
    fetch(
        "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
        ROOT / "dev-v2.0.json",
        "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
    )
