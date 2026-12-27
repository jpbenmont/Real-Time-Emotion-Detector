"""Download GoEmotions (28-class text emotion) and Wav2Vec2 SER (voice tone) models."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import HfApi

from app.config import MODELS_DIR
from scripts.download_assets import _download_parallel, _download_small

# Prefer IPv4 to avoid NAT64 AAAA hangs on some ISPs.
_orig_getaddrinfo = socket.getaddrinfo


def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)


socket.getaddrinfo = _ipv4_getaddrinfo

AUDIO_MODELS = [
    ("goemotions", "SamLowe/roberta-base-go_emotions"),
    ("voice_ser", "Dpngtm/wav2vec2-emotion-recognition"),
]

SKIP_EXTENSIONS = (".png", ".jpg", ".md", ".gitattributes", ".h5", ".ot", ".msgpack", ".onnx")


def download_repo(local_key: str, repo_id: str, workers: int = 16) -> None:
    target_dir = MODELS_DIR / local_key
    target_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    files = api.list_repo_files(repo_id)
    has_safetensors = "model.safetensors" in files

    print(f"\n--- Downloading '{local_key}' ({repo_id}) ---", flush=True)
    for fname in files:
        if "/" in fname:
            continue
        if fname.endswith(SKIP_EXTENSIONS) or fname in {".gitattributes", "training_args.bin"}:
            continue
        if has_safetensors and fname == "pytorch_model.bin":
            continue

        dest = target_dir / fname
        url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}"
        if fname.endswith((".safetensors", ".bin")):
            _download_parallel(url, dest, workers=workers)
        else:
            if dest.exists() and dest.stat().st_size > 10:
                print(f"  [SKIP] {fname}", flush=True)
                continue
            _download_small(url, dest)
            print(f"  [OK] {fname}", flush=True)
    print(f"[OK] Cached '{local_key}' in {target_dir}", flush=True)


def main() -> None:
    for key, repo in AUDIO_MODELS:
        download_repo(key, repo, workers=16)


if __name__ == "__main__":
    main()
