"""Frame and text encoders.

SiglipEncoder runs locally (fits easily in 8 GB in fp16). torch and transformers
are imported lazily so the tracker, metrics and tests run without them.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image

DEFAULT_MODEL = "google/siglip-base-patch16-224"


class SiglipEncoder:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None,
                 fp16: bool = True, lora_path: str | None = None):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if (fp16 and self.device == "cuda") else torch.float32
        self.model = AutoModel.from_pretrained(model_name, dtype=dtype).to(self.device).eval()
        if lora_path:  # fine tuned adapter from scripts/finetune_lora.py (milestone M4)
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, lora_path).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.dtype = dtype

    def embed_images(self, images: list["Image.Image"], batch_size: int = 32) -> np.ndarray:
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(images), batch_size):
                inp = self.processor(images=images[i:i + batch_size], return_tensors="pt")
                pv = inp["pixel_values"].to(self.device, self.dtype)
                f = _pooled(self.model.get_image_features(pixel_values=pv))
                out.append(self.torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        with self.torch.inference_mode():
            inp = self.processor(text=texts, padding="max_length", truncation=True,
                                 return_tensors="pt").to(self.device)
            f = _pooled(self.model.get_text_features(**inp))
            return self.torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()


def _pooled(out):
    """transformers 4.x returns the embedding tensor; 5.x returns an output object
    whose pooler_output is the same (SigLIP applies its head inside each tower)."""
    return out if hasattr(out, "float") else out.pooler_output


class FakeEncoder:
    """Deterministic random vectors. For tests and UI work without a model."""

    def __init__(self, dim: int = 64):
        self.dim = dim

    def _vec(self, key: str) -> np.ndarray:
        seed = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
        v = np.random.default_rng(seed).normal(size=self.dim)
        return v / np.linalg.norm(v)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec("t:" + t) for t in texts])

    def embed_images(self, images: list, batch_size: int = 32) -> np.ndarray:
        return np.stack([self._vec(f"i:{id(im)}") for im in images])
