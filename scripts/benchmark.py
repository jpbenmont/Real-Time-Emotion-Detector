"""Benchmark PyTorch (FP32 / FP16 / BF16) and ONNX Runtime on actual local hardware."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForImageClassification

from app.config import BENCHMARKS_DIR, MODEL_REGISTRY, MODELS_DIR


def benchmark_pytorch(
    model_key: str,
    precision: str,
    warmup: int = 10,
    iters: int = 50,
) -> dict[str, object]:
    spec = MODEL_REGISTRY[model_key]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForImageClassification.from_pretrained(spec.resolve_source()).to(device).eval()
    dummy = torch.randn(1, 3, 224, 224, device=device)

    amp_dtype = None
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if precision == "bf16" and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        elif precision == "fp16":
            amp_dtype = torch.float16
        elif precision != "fp32":
            precision = "fp32"
    else:
        precision = "fp32"

    def step(net: torch.nn.Module) -> None:
        with torch.inference_mode():
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _ = net(pixel_values=dummy)
            else:
                _ = net(pixel_values=dummy)

    for _ in range(warmup):
        step(model)
    if device == "cuda":
        torch.cuda.synchronize()

    latencies_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        step(model)
        if device == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device == "cuda" else None
    )
    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_key": model_key,
        "model_name": spec.display_name,
        "runtime": f"pytorch ({device})",
        "precision": precision,
        "avg_latency_ms": round(avg_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "fps": round(fps, 1),
        "peak_vram_mb": peak_vram,
    }


def benchmark_onnx(model_key: str, warmup: int = 5, iters: int = 30) -> dict[str, object] | None:
    spec = MODEL_REGISTRY[model_key]
    onnx_path = MODELS_DIR / spec.onnx_filename
    if not onnx_path.exists():
        return None

    available = ort.get_available_providers()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in available
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    active_provider = sess.get_providers()[0]
    input_name = sess.get_inputs()[0].name
    dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)

    for _ in range(warmup):
        sess.run(None, {input_name: dummy})

    latencies_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {input_name: dummy})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    runtime_label = "onnx (cuda)" if "CUDA" in active_provider else "onnx (cpu)"
    return {
        "model_key": model_key,
        "model_name": spec.display_name,
        "runtime": runtime_label,
        "precision": "fp32",
        "avg_latency_ms": round(avg_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "fps": round(fps, 1),
        "peak_vram_mb": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark AffectPulse models locally.")
    parser.add_argument(
        "--models",
        nargs="*",
        default=list(MODEL_REGISTRY.keys()),
        choices=list(MODEL_REGISTRY.keys()),
    )
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    precisions = ["fp32", "fp16", "bf16"] if torch.cuda.is_available() else ["fp32"]

    results: list[dict[str, object]] = []
    for key in args.models:
        for prec in precisions:
            print(f"Benchmarking {key} | PyTorch | {prec.upper()} ...")
            row = benchmark_pytorch(key, prec, warmup=args.warmup, iters=args.iters)
            print(
                f"  -> avg={row['avg_latency_ms']} ms | p95={row['p95_latency_ms']} ms "
                f"| {row['fps']} FPS | VRAM={row['peak_vram_mb']} MB"
            )
            results.append(row)

        onnx_row = benchmark_onnx(key, warmup=5, iters=min(25, args.iters))
        if onnx_row is not None:
            print(
                f"Benchmarking {key} | {onnx_row['runtime']} | FP32 ...\n"
                f"  -> avg={onnx_row['avg_latency_ms']} ms | p95={onnx_row['p95_latency_ms']} ms "
                f"| {onnx_row['fps']} FPS"
            )
            results.append(onnx_row)

    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "device": "cuda" if gpu_name else "cpu",
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "batch_size": 1,
        "results": results,
    }
    out_file = BENCHMARKS_DIR / "results.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved benchmark results to {out_file}")


if __name__ == "__main__":
    main()
