"""Export Hugging Face emotion classification models to portable ONNX format."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForImageClassification

from app.config import MODEL_REGISTRY, MODELS_DIR


def export_model_to_onnx(model_key: str, opset: int = 18) -> Path:
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key '{model_key}'. Choose from {list(MODEL_REGISTRY)}.")

    spec = MODEL_REGISTRY[model_key]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = MODELS_DIR / spec.onnx_filename

    print(f"Exporting '{model_key}' ({spec.hf_repo}) -> {output_path} ...")
    t0 = time.perf_counter()
    model = AutoModelForImageClassification.from_pretrained(spec.resolve_source())
    model.eval()
    model.cpu()

    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    class LogitsWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.inner(pixel_values=pixel_values).logits

    wrapped = LogitsWrapper(model).eval()

    with torch.no_grad():
        torch_out = wrapped(dummy).numpy()

    torch.onnx.export(
        wrapped,
        (dummy,),
        str(output_path),
        input_names=["pixel_values"],
        output_names=["logits"],
        dynamic_axes={"pixel_values": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=opset,
        dynamo=False,
    )

    # Sanity-check numerical parity against PyTorch output.
    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"pixel_values": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(
        f"[OK] Exported {output_path.name} ({size_mb:.1f} MB) in {time.perf_counter() - t0:.1f}s "
        f"| max |PT - ONNX| = {max_diff:.2e}"
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export emotion model(s) to ONNX.")
    parser.add_argument(
        "--model",
        default="vit",
        choices=[*MODEL_REGISTRY.keys(), "all"],
        help="Model key to export (or 'all').",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    args = parser.parse_args()

    keys = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]
    for k in keys:
        export_model_to_onnx(k, opset=args.opset)


if __name__ == "__main__":
    main()
