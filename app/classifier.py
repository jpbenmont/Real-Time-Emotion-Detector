"""Pluggable emotion classification backends (PyTorch CUDA BF16/FP16 & ONNX Runtime)."""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

from app.config import (
    CANONICAL_EMOTIONS,
    MODEL_REGISTRY,
    MODELS_DIR,
    ModelSpec,
    normalize_label,
)

logger = logging.getLogger(__name__)


def resolve_device(requested: str = "auto") -> str:
    """Resolve runtime device ('cuda' or 'cpu')."""
    if requested == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_vram_mb(device: str) -> float | None:
    """Return currently allocated PyTorch GPU VRAM in MB, or None on CPU."""
    if device.startswith("cuda") and torch.cuda.is_available():
        return round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    return None


def _build_canonical_index_map(id2label: dict[int, str]) -> list[str]:
    return [normalize_label(id2label[idx]) for idx in sorted(id2label.keys())]


def _probs_to_canonical(row: np.ndarray, labels: list[str]) -> dict[str, float]:
    out: dict[str, float] = {e: 0.0 for e in CANONICAL_EMOTIONS}
    for idx, label in enumerate(labels):
        if idx >= len(row):
            break
        if label in out:
            out[label] += float(row[idx])
        else:
            out[label] = float(row[idx])
    total = sum(out.values())
    if total > 0.0:
        out = {k: v / total for k, v in out.items()}
    return out


class EmotionBackend(ABC):
    """Abstract provider interface so PyTorch, ONNX, or future VLM models are hot-swappable."""

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        self.runtime_name: str = "unknown"
        self.device: str = "cpu"
        self.precision: str = "fp32"
        self.labels: list[str] = list(CANONICAL_EMOTIONS)

    @abstractmethod
    def predict_batch(self, crops_bgr: list[np.ndarray]) -> list[dict[str, float]]:
        """Run batched emotion classification on BGR face crops."""

    @abstractmethod
    def close(self) -> None:
        """Release model memory / GPU cache."""


class PyTorchEmotionBackend(EmotionBackend):
    """Hugging Face image classification backend with CUDA BF16/FP16 autocast."""

    def __init__(
        self,
        spec: ModelSpec,
        device: str = "auto",
        precision: Literal["bf16", "fp16", "fp32"] = "bf16",
    ) -> None:
        super().__init__(spec)
        self.runtime_name = "pytorch"
        self.device = resolve_device(device)
        self.precision = self._resolve_precision(precision)

        logger.info(
            "Loading PyTorch model '%s' (%s) on %s [%s]...",
            spec.key,
            spec.hf_repo,
            self.device,
            self.precision,
        )
        t0 = time.perf_counter()
        source = spec.resolve_source()
        self.processor = AutoImageProcessor.from_pretrained(source)
        self.model = AutoModelForImageClassification.from_pretrained(source)
        self.model.to(self.device)
        self.model.eval()

        raw_id2label = {int(k): str(v) for k, v in self.model.config.id2label.items()}
        self.labels = _build_canonical_index_map(raw_id2label)
        self._amp_dtype = self._get_amp_dtype()

        # Single warmup pass so CUDA kernels are compiled before the first user frame.
        dummy = torch.zeros((1, 3, 224, 224), device=self.device)
        with torch.inference_mode():
            if self._amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=self._amp_dtype):
                    _ = self.model(pixel_values=dummy)
            else:
                _ = self.model(pixel_values=dummy)

        logger.info(
            "Loaded '%s' in %.2fs | labels=%s",
            spec.key,
            time.perf_counter() - t0,
            self.labels,
        )

    def _resolve_precision(self, requested: str) -> str:
        if self.device != "cuda":
            return "fp32"
        if requested == "bf16" and torch.cuda.is_bf16_supported():
            return "bf16"
        if requested in {"bf16", "fp16"}:
            return "fp16"
        return "fp32"

    def _get_amp_dtype(self) -> torch.dtype | None:
        if self.device != "cuda":
            return None
        if self.precision == "bf16":
            return torch.bfloat16
        if self.precision == "fp16":
            return torch.float16
        return None

    def predict_batch(self, crops_bgr: list[np.ndarray]) -> list[dict[str, float]]:
        if not crops_bgr:
            return []

        pil_images = [Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)) for crop in crops_bgr]
        inputs = self.processor(images=pil_images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device, non_blocking=True)

        with torch.inference_mode():
            if self._amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=self._amp_dtype):
                    logits = self.model(pixel_values=pixel_values).logits
            else:
                logits = self.model(pixel_values=pixel_values).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()

        return [_probs_to_canonical(row, self.labels) for row in probs]

    def close(self) -> None:
        del self.model
        del self.processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class ONNXEmotionBackend(EmotionBackend):
    """Portable ONNX Runtime backend (auto-selects CUDA provider if available, else CPU)."""

    def __init__(self, spec: ModelSpec, onnx_path: Path | None = None) -> None:
        super().__init__(spec)
        import onnxruntime as ort

        self.runtime_name = "onnx"
        self.onnx_path = onnx_path or (MODELS_DIR / spec.onnx_filename)
        if not self.onnx_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found at '{self.onnx_path}'. "
                f"Run: python scripts/export_onnx.py --model {spec.key}"
            )

        source = spec.resolve_source()
        self.processor = AutoImageProcessor.from_pretrained(source)
        hf_config = AutoConfig.from_pretrained(source, trust_remote_code=False)
        raw_id2label = {int(k): str(v) for k, v in hf_config.id2label.items()}
        self.labels = _build_canonical_index_map(raw_id2label)

        available = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.onnx_path), sess_opts, providers=providers)
        active_provider = self.session.get_providers()[0]
        self.device = "cuda" if "CUDA" in active_provider else "cpu"
        self.precision = "fp32"
        self.input_name = self.session.get_inputs()[0].name
        logger.info("Loaded ONNX '%s' with provider=%s", spec.key, active_provider)

    def predict_batch(self, crops_bgr: list[np.ndarray]) -> list[dict[str, float]]:
        if not crops_bgr:
            return []

        pil_images = [Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)) for crop in crops_bgr]
        inputs = self.processor(images=pil_images, return_tensors="np")
        pixel_values = inputs["pixel_values"].astype(np.float32)

        logits = self.session.run(None, {self.input_name: pixel_values})[0]
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=-1, keepdims=True)
        return [_probs_to_canonical(row, self.labels) for row in probs]

    def close(self) -> None:
        del self.session


def onnx_exists(model_key: str) -> bool:
    spec = MODEL_REGISTRY.get(model_key)
    if spec is None:
        return False
    return (MODELS_DIR / spec.onnx_filename).exists()


class ModelManager:
    """Thread-safe lifecycle manager for hot-swapping active emotion models and runtimes."""

    def __init__(
        self,
        default_model: str = "convnextv2",
        default_runtime: Literal["pytorch", "onnx"] = "pytorch",
        device: str = "auto",
        precision: Literal["bf16", "fp16", "fp32"] = "bf16",
    ) -> None:
        self._lock = threading.Lock()
        self.device_pref = device
        self.precision_pref = precision
        self.active_key = default_model
        self.active_runtime = default_runtime
        self._backend: EmotionBackend | None = None

    @property
    def backend(self) -> EmotionBackend:
        with self._lock:
            if self._backend is None:
                self._backend = self._load_locked(self.active_key, self.active_runtime)
            return self._backend

    @property
    def is_loaded(self) -> bool:
        return self._backend is not None

    def _load_locked(self, model_key: str, runtime: str) -> EmotionBackend:
        if model_key not in MODEL_REGISTRY:
            choices = list(MODEL_REGISTRY)
            raise ValueError(f"Unknown model key '{model_key}'. Choose from {choices}.")
        spec = MODEL_REGISTRY[model_key]
        if runtime == "onnx":
            return ONNXEmotionBackend(spec)
        return PyTorchEmotionBackend(
            spec,
            device=self.device_pref,
            precision=self.precision_pref,
        )

    def ensure_loaded(self) -> EmotionBackend:
        return self.backend

    def switch(
        self, model_key: str, runtime: Literal["pytorch", "onnx"] = "pytorch"
    ) -> EmotionBackend:
        with self._lock:
            if (
                self._backend is not None
                and self.active_key == model_key
                and self.active_runtime == runtime
            ):
                return self._backend

            if self._backend is not None:
                old = self._backend
                self._backend = None
                old.close()

            new_backend = self._load_locked(model_key, runtime)
            self._backend = new_backend
            self.active_key = model_key
            self.active_runtime = runtime
            return new_backend

    def close(self) -> None:
        with self._lock:
            if self._backend is not None:
                self._backend.close()
                self._backend = None
