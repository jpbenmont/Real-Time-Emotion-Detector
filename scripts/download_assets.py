"""Download YuNet face detector and Hugging Face emotion models into models/.

Supports resumable multi-threaded IPv4 HTTP Range downloads to avoid NAT64 stalls
and speed up transfers on throttled single-connection networks.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import model_info
from transformers import AutoConfig

from app.config import MODEL_REGISTRY, MODELS_DIR
from app.detector import ensure_yunet_model
from app.mesh import ensure_face_landmarker_model

MODEL_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")

# Prefer IPv4 to avoid hanging NAT64 AAAA addresses on some ISPs.
_orig_getaddrinfo = socket.getaddrinfo


def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)


socket.getaddrinfo = _ipv4_getaddrinfo


def _download_small(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "AffectPulse/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        dest.write_bytes(resp.read())


def _download_parallel(
    url: str,
    dest: Path,
    workers: int = 16,
    chunk_size: int = 4 * 1024 * 1024,
) -> None:
    """Download a large file via concurrent HTTP Range requests with resume support."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    parts_dir = dest.parent / f".{dest.name}.parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    # Resolve redirect once so every worker reuses the signed CDN URL.
    with urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "AffectPulse/1.0"}), timeout=30
    ) as resp:
        final_url = resp.geturl()
        total_size = int(resp.headers.get("Content-Length") or 0)

    if total_size <= 0:
        _download_small(url, dest)
        return

    if dest.exists() and dest.stat().st_size == total_size:
        print(f"  [SKIP] {dest.name} already complete ({total_size / (1024 * 1024):.1f} MB)")
        return

    ranges: list[tuple[int, int, int]] = []
    idx = 0
    for start in range(0, total_size, chunk_size):
        end = min(start + chunk_size - 1, total_size - 1)
        ranges.append((idx, start, end))
        idx += 1

    lock = threading.Lock()
    done_bytes = 0
    last_print = [0.0]
    t0 = time.perf_counter()

    def fetch_part(item: tuple[int, int, int]) -> None:
        nonlocal done_bytes
        part_idx, start, end = item
        expected = end - start + 1
        part_path = parts_dir / f"part_{part_idx:04d}.bin"
        if part_path.exists() and part_path.stat().st_size == expected:
            with lock:
                done_bytes += expected
            return

        for attempt in range(1, 6):
            try:
                req = urllib.request.Request(
                    final_url,
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "User-Agent": "AffectPulse/1.0",
                    },
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = resp.read()
                if len(data) != expected:
                    raise OSError(f"Short read: got {len(data)}, expected {expected}")
                part_path.write_bytes(data)
                with lock:
                    done_bytes += expected
                    now = time.perf_counter()
                    if now - last_print[0] >= 5.0 or done_bytes == total_size:
                        pct = (done_bytes / total_size) * 100.0
                        elapsed = max(0.1, now - t0)
                        speed_mb = (done_bytes / (1024 * 1024)) / elapsed
                        print(
                            f"    {dest.name}: {pct:5.1f}% "
                            f"({done_bytes / (1024 * 1024):.1f}/"
                            f"{total_size / (1024 * 1024):.1f} MB) "
                            f"@ {speed_mb:.2f} MB/s",
                            flush=True,
                        )
                        last_print[0] = now
                return
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(1.5 * attempt)

    print(
        f"  Downloading {dest.name} ({total_size / (1024 * 1024):.1f} MB, "
        f"{len(ranges)} chunks, {workers} workers)...",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(fetch_part, ranges))

    tmp_out = dest.with_suffix(dest.suffix + ".tmp")
    with tmp_out.open("wb") as out_f:
        for part_idx, _, _ in ranges:
            part_path = parts_dir / f"part_{part_idx:04d}.bin"
            out_f.write(part_path.read_bytes())
    tmp_out.replace(dest)

    for part_file in parts_dir.glob("*.bin"):
        part_file.unlink(missing_ok=True)
    parts_dir.rmdir()
    print(f"  [DONE] {dest.name} verified ({dest.stat().st_size / (1024 * 1024):.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download AffectPulse pretrained assets.")
    parser.add_argument(
        "--models",
        nargs="*",
        default=list(MODEL_REGISTRY.keys()),
        choices=list(MODEL_REGISTRY.keys()),
        help="Model keys to download (default: all).",
    )
    parser.add_argument("--workers", type=int, default=16, help="Parallel Range workers.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    yunet_path = ensure_yunet_model()
    print(f"[OK] YuNet ONNX: {yunet_path} ({yunet_path.stat().st_size:,} bytes)", flush=True)
    mp_path = ensure_face_landmarker_model()
    print(
        f"[OK] MediaPipe FaceLandmarker: {mp_path} ({mp_path.stat().st_size:,} bytes)",
        flush=True,
    )

    for key in args.models:
        spec = MODEL_REGISTRY[key]
        target_dir = MODELS_DIR / key
        print(f"\n--- Inspecting & downloading '{key}' ({spec.hf_repo}) ---", flush=True)
        try:
            info = model_info(spec.hf_repo)
            card_license = (info.card_data or {}).get("license") if info.card_data else None
            print(f"  License metadata : {card_license}", flush=True)
            print(f"  Downloads        : {info.downloads}", flush=True)
        except Exception as exc:
            print(f"  [WARN] Could not fetch HF metadata: {exc}", flush=True)

        for fname in MODEL_FILES:
            dest = target_dir / fname
            url = f"https://huggingface.co/{spec.hf_repo}/resolve/main/{fname}"
            if fname.endswith(".safetensors"):
                if args.force and dest.exists():
                    dest.unlink()
                _download_parallel(url, dest, workers=args.workers)
            else:
                if dest.exists() and dest.stat().st_size > 100 and not args.force:
                    print(f"  [SKIP] {fname}", flush=True)
                    continue
                _download_small(url, dest)
                print(f"  [OK] {fname}", flush=True)

        cfg = AutoConfig.from_pretrained(str(target_dir))
        print(f"  id2label         : {cfg.id2label}", flush=True)
        print(f"[OK] Cached '{key}' in {target_dir}", flush=True)


if __name__ == "__main__":
    main()
