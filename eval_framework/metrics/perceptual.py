"""Perceptual and deep-feature metrics (LPIPS, DINOv2, DINOv3, CLIP, SigLIP 2, Perception Encoder)."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from eval_framework.cache import CacheManager, fingerprint_array_dict
from eval_framework.metrics.base import BaseMetric, MetricContext, MetricResult, MetricSpec
from eval_framework.registry import register_metric

_MODEL_CACHE: Dict[str, Any] = {}


def _require_torch():
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch, device


def _rgb_uint8_to_tensor(rgb: np.ndarray, torch, device):
    x = np.asarray(rgb)
    if x.ndim == 4 and x.shape[-1] in (1, 3):
        t = torch.from_numpy(x).permute(0, 3, 1, 2)
    else:
        t = torch.from_numpy(x)
    t = t.to(device=device, dtype=torch.float32)
    if t.max() > 1.0:
        t = t / 255.0
    return t.clamp(0.0, 1.0)


def _cached_embeddings(
    rgb: np.ndarray,
    cache: Optional[CacheManager],
    dataset_name: str,
    scene_id: Any,
    metric_name: str,
    checkpoint: str,
    compute_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Compute or retrieve cached L2-normalized image embeddings of shape (B, D)."""
    rgb_u8 = np.asarray(rgb, dtype=np.uint8)
    fp = fingerprint_array_dict({"rgb": rgb_u8})
    key = f"{fp}_{checkpoint.replace('/', '_')}"
    ns = f"embeddings/{dataset_name}/scene_{scene_id}/{metric_name}"
    if cache is not None:
        cached = cache.load_npz(ns, key)
        if cached is not None and "emb" in cached:
            return cached["emb"]
    emb = compute_fn(rgb_u8).astype(np.float32)
    if cache is not None:
        cache.save_npz(ns, key, {"emb": emb})
    return emb


class _CosineEmbeddingMetric(BaseMetric):
    """Shared base for frozen vision-backbone cosine similarity metrics."""

    default_checkpoint: str = ""

    def __init__(self, checkpoint: Optional[str] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.checkpoint = checkpoint or self.default_checkpoint

    def _load_embedder(self) -> Tuple[Optional[Callable[[np.ndarray], np.ndarray]], str]:
        raise NotImplementedError

    def evaluate(self, ctx: MetricContext) -> MetricResult:
        if ctx.target_rgb is None or ctx.candidate_rgb is None:
            return MetricResult(None, status="unavailable", reason="RGB images are required")
        try:
            embedder, reason = self._load_embedder()
        except Exception as exc:
            return MetricResult(None, status="unavailable", reason=f"{self.spec.name} unavailable: {type(exc).__name__}: {exc}")
        if embedder is None:
            return MetricResult(None, status="unavailable", reason=reason)

        try:
            tgt_emb = _cached_embeddings(
                ctx.target_rgb, ctx.cache, ctx.dataset_name, ctx.scene_id, self.spec.name, self.checkpoint, embedder
            )
            cand_emb = _cached_embeddings(
                ctx.candidate_rgb, ctx.cache, ctx.dataset_name, ctx.scene_id, self.spec.name, self.checkpoint, embedder
            )
        except Exception as exc:
            return MetricResult(None, status="unavailable", reason=f"{self.spec.name} inference failed: {type(exc).__name__}: {exc}")

        sim = np.clip((tgt_emb * cand_emb).sum(axis=-1), -1.0, 1.0)
        return MetricResult(sim.astype(np.float64), status="ok", reason="ok")


@register_metric("LPIPS")
class LPIPSMetric(BaseMetric):
    spec = MetricSpec(
        name="LPIPS",
        category="perceptual",
        higher_is_better=False,
        required_inputs=("rgb",),
        supports_optimization=False,
        assumptions="Learned perceptual patch distance using frozen VGG/AlexNet features.",
        limitations="Requires `lpips` package and pretrained weights; spatially local rather than pure pose geometry.",
    )

    def __init__(self, checkpoint: Optional[str] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.net = checkpoint or "vgg"

    def evaluate(self, ctx: MetricContext) -> MetricResult:
        if ctx.target_rgb is None or ctx.candidate_rgb is None:
            return MetricResult(None, status="unavailable", reason="RGB images are required")
        try:
            torch, device = _require_torch()
            import lpips
        except Exception as exc:
            return MetricResult(None, status="unavailable", reason=f"LPIPS unavailable: {type(exc).__name__}: {exc}")

        key = f"lpips::{self.net}::{device}"
        if key not in _MODEL_CACHE:
            try:
                _MODEL_CACHE[key] = lpips.LPIPS(net=self.net).to(device).eval()
            except Exception as exc:
                return MetricResult(None, status="unavailable", reason=f"Failed to load LPIPS({self.net}): {exc}")

        model = _MODEL_CACHE[key]
        t_img = _rgb_uint8_to_tensor(ctx.target_rgb, torch, device) * 2.0 - 1.0
        c_img = _rgb_uint8_to_tensor(ctx.candidate_rgb, torch, device) * 2.0 - 1.0
        vals = []
        with torch.no_grad():
            for i in range(0, len(t_img), 32):
                d = model(c_img[i : i + 32], t_img[i : i + 32]).view(-1)
                vals.append(d.detach().cpu().numpy())
        return MetricResult(np.concatenate(vals).astype(np.float64), status="ok", reason="ok")


@register_metric("DINOv2")
class DINOv2Metric(_CosineEmbeddingMetric):
    spec = MetricSpec(
        name="DINOv2",
        category="perceptual",
        higher_is_better=True,
        required_inputs=("rgb",),
        supports_optimization=False,
        assumptions="Cosine similarity of L2-normalized DINOv2 CLS embeddings (reuses `utils.embed` on default checkpoint).",
        limitations="Global semantic features can remain high under mirror/rotation ambiguities or viewpoint shifts.",
    )
    default_checkpoint = "facebook/dinov2-base"

    def _load_embedder(self):
        torch, device = _require_torch()
        if self.checkpoint == "facebook/dinov2-base" and device.type == "cuda":
            from utils import embed

            def run_utils(rgb_u8: np.ndarray) -> np.ndarray:
                t = _rgb_uint8_to_tensor(rgb_u8, torch, device)
                return embed(t, which="dino").detach().cpu().numpy()

            return run_utils, "ok"

        import torch.nn.functional as F
        from transformers import AutoModel

        key = f"dinov2::{self.checkpoint}::{device}"
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = AutoModel.from_pretrained(self.checkpoint).to(device).eval()
        model = _MODEL_CACHE[key]
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        def run(rgb_u8: np.ndarray) -> np.ndarray:
            x = _rgb_uint8_to_tensor(rgb_u8, torch, device)
            out = []
            with torch.no_grad():
                for i in range(0, len(x), 32):
                    inp = (x[i : i + 32] - mean) / std
                    z = model(pixel_values=inp).last_hidden_state[:, 0]
                    out.append(F.normalize(z.float(), dim=-1).cpu().numpy())
            return np.concatenate(out, axis=0)

        return run, "ok"


@register_metric("DINOv3")
class DINOv3Metric(_CosineEmbeddingMetric):
    spec = MetricSpec(
        name="DINOv3",
        category="perceptual",
        higher_is_better=True,
        required_inputs=("rgb",),
        supports_optimization=False,
        assumptions="Cosine similarity of L2-normalized DINOv3 global image embeddings.",
        limitations="Requires `transformers` support and Hugging Face weight access for the configured DINOv3 checkpoint.",
    )
    default_checkpoint = "facebook/dinov3-vitb16-pretrain-lvd1689m"

    def _load_embedder(self):
        torch, device = _require_torch()
        import torch.nn.functional as F
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModel

        key = f"dinov3::{self.checkpoint}::{device}"
        if key not in _MODEL_CACHE:
            proc = AutoImageProcessor.from_pretrained(self.checkpoint)
            model = AutoModel.from_pretrained(self.checkpoint).to(device).eval()
            _MODEL_CACHE[key] = (proc, model)
        proc, model = _MODEL_CACHE[key]

        def run(rgb_u8: np.ndarray) -> np.ndarray:
            out = []
            with torch.no_grad():
                for i in range(0, len(rgb_u8), 32):
                    imgs = [Image.fromarray(arr) for arr in rgb_u8[i : i + 32]]
                    inputs = proc(images=imgs, return_tensors="pt").to(device)
                    outputs = model(**inputs)
                    z = outputs.pooler_output if getattr(outputs, "pooler_output", None) is not None else outputs.last_hidden_state[:, 0]
                    out.append(F.normalize(z.float(), dim=-1).cpu().numpy())
            return np.concatenate(out, axis=0)

        return run, "ok"


@register_metric("CLIP")
class CLIPMetric(_CosineEmbeddingMetric):
    spec = MetricSpec(
        name="CLIP",
        category="perceptual",
        higher_is_better=True,
        required_inputs=("rgb",),
        supports_optimization=False,
        assumptions="Cosine similarity of L2-normalized CLIP image embeddings (reuses `utils.embed` on default checkpoint).",
        limitations="Trained for semantic image-text alignment; relatively insensitive to metric camera pose changes.",
    )
    default_checkpoint = "openai/clip-vit-base-patch32"

    def _load_embedder(self):
        torch, device = _require_torch()
        if self.checkpoint == "openai/clip-vit-base-patch32" and device.type == "cuda":
            from utils import embed

            def run_utils(rgb_u8: np.ndarray) -> np.ndarray:
                t = _rgb_uint8_to_tensor(rgb_u8, torch, device)
                return embed(t, which="clip").detach().cpu().numpy()

            return run_utils, "ok"

        import torch.nn.functional as F
        from transformers import CLIPModel

        key = f"clip::{self.checkpoint}::{device}"
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = CLIPModel.from_pretrained(self.checkpoint).to(device).eval()
        model = _MODEL_CACHE[key]
        mean = torch.tensor([0.4815, 0.4578, 0.4082], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.2686, 0.2613, 0.2758], device=device).view(1, 3, 1, 1)

        def run(rgb_u8: np.ndarray) -> np.ndarray:
            x = _rgb_uint8_to_tensor(rgb_u8, torch, device)
            out = []
            with torch.no_grad():
                for i in range(0, len(x), 32):
                    z = model.get_image_features(pixel_values=(x[i : i + 32] - mean) / std)
                    if not torch.is_tensor(z):
                        z = z.pooler_output
                    out.append(F.normalize(z.float(), dim=-1).cpu().numpy())
            return np.concatenate(out, axis=0)

        return run, "ok"


@register_metric("SigLIP 2", aliases=["SigLIP2", "SigLIP_2"])
class SigLIP2Metric(_CosineEmbeddingMetric):
    spec = MetricSpec(
        name="SigLIP 2",
        category="perceptual",
        higher_is_better=True,
        required_inputs=("rgb",),
        supports_optimization=False,
        assumptions="Cosine similarity of L2-normalized SigLIP 2 vision embeddings.",
        limitations="Semantic VLM representation; may under-penalize small viewpoint/focal errors.",
    )
    default_checkpoint = "google/siglip2-base-patch16-224"

    def _load_embedder(self):
        torch, device = _require_torch()
        import torch.nn.functional as F
        from PIL import Image
        from transformers import AutoModel, AutoProcessor

        key = f"siglip2::{self.checkpoint}::{device}"
        if key not in _MODEL_CACHE:
            proc = AutoProcessor.from_pretrained(self.checkpoint)
            model = AutoModel.from_pretrained(self.checkpoint).to(device).eval()
            _MODEL_CACHE[key] = (proc, model)
        proc, model = _MODEL_CACHE[key]

        def run(rgb_u8: np.ndarray) -> np.ndarray:
            out = []
            with torch.no_grad():
                for i in range(0, len(rgb_u8), 32):
                    imgs = [Image.fromarray(arr) for arr in rgb_u8[i : i + 32]]
                    inputs = proc(images=imgs, return_tensors="pt").to(device)
                    if hasattr(model, "get_image_features"):
                        z = model.get_image_features(**inputs)
                    else:
                        outputs = model(**inputs)
                        z = outputs.pooler_output if getattr(outputs, "pooler_output", None) is not None else outputs.last_hidden_state.mean(dim=1)
                    if not torch.is_tensor(z):
                        z = z.pooler_output
                    out.append(F.normalize(z.float(), dim=-1).cpu().numpy())
            return np.concatenate(out, axis=0)

        return run, "ok"


@register_metric("Perception Encoder", aliases=["PerceptionEncoder", "PE", "PE-Core"])
class PerceptionEncoderMetric(_CosineEmbeddingMetric):
    spec = MetricSpec(
        name="Perception Encoder",
        category="perceptual",
        higher_is_better=True,
        required_inputs=("rgb",),
        supports_optimization=False,
        assumptions="Cosine similarity using Meta's Perception Encoder (`perception_metric.PerceptionEncoder`).",
        limitations="Requires optional `perception_models` package; global embedding insensitive to minor pose shifts.",
    )
    default_checkpoint = "PE-Core-B16-224"

    def _load_embedder(self):
        torch, device = _require_torch()
        import perception_metric

        key = f"pe::{self.checkpoint}::{device}"
        if key not in _MODEL_CACHE:
            orig_ckpt = perception_metric.PE_CHECKPOINT
            try:
                perception_metric.PE_CHECKPOINT = self.checkpoint
                _MODEL_CACHE[key] = perception_metric.PerceptionEncoder(device)
            finally:
                perception_metric.PE_CHECKPOINT = orig_ckpt
        pe = _MODEL_CACHE[key]

        def run(rgb_u8: np.ndarray) -> np.ndarray:
            t = _rgb_uint8_to_tensor(rgb_u8, torch, device)
            return pe.embed(t).detach().cpu().numpy()

        return run, "ok"
