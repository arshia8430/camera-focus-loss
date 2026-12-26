"""Perceptual metrics (LPIPS, DINO, CLIP, SigLIP 2, Clipstral, Perception Encoder)."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from eval_framework.cache import CacheManager, fingerprint_array_dict, fingerprint_payload
from eval_framework.metrics.base import BaseMetric, MetricContext, MetricResult, MetricSpec
from eval_framework.registry import register_metric

_MODEL_CACHE: Dict[str, Any] = {}
_ACTIVE_GPU_MODEL = None


def release_perceptual_gpu() -> None:
    """Keep cached weights on host memory before a heavyweight scene is loaded."""
    global _ACTIVE_GPU_MODEL
    if _ACTIVE_GPU_MODEL is not None:
        _ACTIVE_GPU_MODEL.to("cpu")
        _ACTIVE_GPU_MODEL = None


def _activate_model(model, device):
    """Transfer at most one perceptual backbone to the GPU at a time."""
    global _ACTIVE_GPU_MODEL
    if device.type != "cuda":
        return model.to(device)
    if _ACTIVE_GPU_MODEL is not model:
        release_perceptual_gpu()
        try:
            model.to(device)
        except RuntimeError:
            model.to("cpu")
            raise
        _ACTIVE_GPU_MODEL = model
    return model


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
    return t.to(device=device, dtype=torch.float32).div(255)


def _transformer_embedder(checkpoint, output):
    torch, device = _require_torch()
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, AutoModel

    key = f"transformer::{checkpoint}::{device}"
    if key not in _MODEL_CACHE:
        processor = AutoImageProcessor.from_pretrained(checkpoint)
        model = AutoModel.from_pretrained(checkpoint).eval()
        _MODEL_CACHE[key] = processor, model
    processor, model = _MODEL_CACHE[key]

    @torch.inference_mode()
    def encode(rgb):
        _activate_model(model, device)
        batches = []
        for i in range(0, len(rgb), 16):
            inputs = processor(images=list(rgb[i:i + 16]), return_tensors="pt").to(device)
            if output == "projected":
                features = model.get_image_features(**inputs, return_dict=True)
                if not torch.is_tensor(features):
                    features = features.pooler_output
            else:
                features = model(**inputs, return_dict=True).last_hidden_state[:, 0]
            if features.ndim != 2 or not torch.isfinite(features).all() or (features.norm(dim=-1) == 0).any():
                raise ValueError(f"{checkpoint} returned invalid image embeddings")
            batches.append(F.normalize(features.float(), dim=-1).cpu().numpy())
        return np.concatenate(batches, axis=0)

    return encode


def _timm_cls_embedder(checkpoint):
    import timm
    from PIL import Image

    torch, device = _require_torch()
    key = f"timm-cls::{checkpoint}::{device}"
    if key not in _MODEL_CACHE:
        model = timm.create_model(checkpoint, pretrained=True).eval()
        preprocess = timm.data.create_transform(**timm.data.resolve_model_data_config(model), is_training=False)
        _MODEL_CACHE[key] = preprocess, model
    preprocess, model = _MODEL_CACHE[key]

    @torch.inference_mode()
    def encode(rgb):
        _activate_model(model, device)
        batches = []
        for start in range(0, len(rgb), 16):
            inputs = torch.stack([preprocess(Image.fromarray(image)) for image in rgb[start:start + 16]]).to(device)
            tokens = model.forward_features(inputs)
            if tokens.ndim != 3 or tokens.shape[1] == 0:
                raise ValueError(f"{checkpoint} must return image token sequences with a CLS token")
            features = tokens[:, 0].float()
            batches.append(torch.nn.functional.normalize(features, dim=-1).cpu().numpy())
        return np.concatenate(batches, axis=0)

    return encode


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
    key = fingerprint_payload({"rgb": fp, "checkpoint": checkpoint, "embedding_version": 3})
    ns = "embeddings/" + fingerprint_payload({"dataset": dataset_name, "scene": scene_id, "metric": metric_name})
    if cache is not None:
        cached = cache.load_npz(ns, key)
        if cached is not None and "emb" in cached:
            return cached["emb"]
    # Individual-image entries permit reuse across different pair batches and
    # repeated optimizer checkpoints. Retain the batch key for existing caches.
    image_keys = [fingerprint_array_dict({"rgb": item}) for item in rgb_u8]
    unique_indices = {key: i for i, key in enumerate(image_keys)}
    by_key = {}
    missing = []
    for image_key, i in unique_indices.items():
        single_key = fingerprint_payload({"rgb": image_key, "checkpoint": checkpoint, "embedding_version": 3})
        cached = cache.load_npz(ns + "/images", single_key) if cache is not None else None
        if cached is not None and "emb" in cached:
            by_key[image_key] = cached["emb"]
        else:
            missing.append((image_key, i, single_key))
    if missing:
        computed = compute_fn(rgb_u8[[item[1] for item in missing]]).astype(np.float32)
        if computed.ndim != 2 or len(computed) != len(missing) or not np.isfinite(computed).all():
            raise ValueError("Encoder must return one finite feature vector per input image")
        if not np.allclose(np.linalg.norm(computed, axis=1), 1.0, atol=1e-4):
            raise ValueError("Encoder returned non-unit feature vectors")
        for (image_key, _, single_key), vector in zip(missing, computed):
            by_key[image_key] = vector
            if cache is not None:
                cache.save_npz(ns + "/images", single_key, {"emb": vector})
    emb = np.stack([by_key[image_key] for image_key in image_keys])
    if cache is not None:
        cache.save_npz(ns, key, {"emb": emb})
    return emb


class _CosineEmbeddingMetric(BaseMetric):
    """Shared base for frozen vision-backbone cosine similarity metrics."""

    default_checkpoint: str = ""

    def __init__(self, checkpoint: Optional[str] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.checkpoint = checkpoint or self.default_checkpoint
        self.cache_checkpoint = self.checkpoint
        self._embedder = None
        self._load_error = None

    def _load_embedder(self) -> Tuple[Optional[Callable[[np.ndarray], np.ndarray]], str]:
        raise NotImplementedError

    def evaluate(self, ctx: MetricContext) -> MetricResult:
        if ctx.target_rgb is None or ctx.candidate_rgb is None:
            return MetricResult(None, status="unavailable", reason="RGB images are required")
        if self._embedder is None and self._load_error is None:
            try:
                self._embedder, reason = self._load_embedder()
                if self._embedder is None:
                    self._load_error = reason
            except Exception as exc:
                self._load_error = f"{self.spec.name} unavailable: {type(exc).__name__}: {exc}"
        if self._load_error is not None:
            return MetricResult(None, status="unavailable", reason=self._load_error)

        try:
            tgt_emb = _cached_embeddings(
                ctx.target_rgb, ctx.cache, ctx.dataset_name, ctx.scene_id, self.spec.name, self.cache_checkpoint, self._embedder
            )
            cand_emb = _cached_embeddings(
                ctx.candidate_rgb, ctx.cache, ctx.dataset_name, ctx.scene_id, self.spec.name, self.cache_checkpoint, self._embedder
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
        supports_optimization=True,
        assumptions="Learned perceptual patch distance using frozen VGG/AlexNet features.",
        limitations="Requires `lpips` package and pretrained weights; spatially local rather than pure pose geometry.",
    )

    def __init__(self, checkpoint: Optional[str] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.net = checkpoint or "vgg"
        self._load_error = None

    def rgb_objective(self, device):
        import lpips
        import torch.nn.functional as F

        key = f"lpips::{self.net}::{device}"
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = lpips.LPIPS(net=self.net).eval().requires_grad_(False)
        model = _MODEL_CACHE[key]

        def distance(candidate, target):
            _activate_model(model, device)
            if min(candidate.shape[-2:]) < 32:
                size = tuple(max(x, 32) for x in candidate.shape[-2:])
                candidate = F.interpolate(candidate, size=size, mode="bilinear", align_corners=False)
                target = F.interpolate(target, size=size, mode="bilinear", align_corners=False)
            return model(candidate * 2 - 1, target * 2 - 1).flatten()

        return distance

    def evaluate(self, ctx: MetricContext) -> MetricResult:
        if ctx.target_rgb is None or ctx.candidate_rgb is None:
            return MetricResult(None, status="unavailable", reason="RGB images are required")
        if self._load_error is not None:
            return MetricResult(None, status="unavailable", reason=self._load_error)
        try:
            torch, device = _require_torch()
            distance = self.rgb_objective(device)
        except Exception as exc:
            self._load_error = f"LPIPS unavailable: {type(exc).__name__}: {exc}"
            return MetricResult(None, status="unavailable", reason=self._load_error)
        t_img = _rgb_uint8_to_tensor(ctx.target_rgb, torch, device)
        c_img = _rgb_uint8_to_tensor(ctx.candidate_rgb, torch, device)
        vals = []
        try:
            with torch.no_grad():
                for i in range(0, len(t_img), 16):
                    d = distance(c_img[i : i + 16], t_img[i : i + 16])
                    vals.append(d.cpu().numpy())
        except Exception as exc:
            return MetricResult(None, status="unavailable", reason=f"LPIPS inference failed: {exc}")
        return MetricResult(np.concatenate(vals).astype(np.float64), status="ok", reason="ok")


@register_metric("DINOv2")
class DINOv2Metric(_CosineEmbeddingMetric):
    spec = MetricSpec(
        name="DINOv2",
        category="perceptual",
        higher_is_better=True,
        required_inputs=("rgb",),
        supports_optimization=False,
        assumptions="Cosine similarity of L2-normalized DINOv2 CLS embeddings using checkpoint preprocessing.",
        limitations="Global semantic features can remain high under mirror/rotation ambiguities or viewpoint shifts.",
    )
    default_checkpoint = "facebook/dinov2-base"

    def _load_embedder(self):
        return _transformer_embedder(self.checkpoint, "cls"), "ok"


@register_metric("DINOv3")
class DINOv3Metric(_CosineEmbeddingMetric):
    spec = MetricSpec(
        name="DINOv3",
        category="perceptual",
        higher_is_better=True,
        required_inputs=("rgb",),
        supports_optimization=False,
        assumptions="Cosine similarity of L2-normalized DINOv3 global image embeddings.",
        limitations="Requires a compatible Transformers or timm backend and access to the configured weights.",
    )
    default_checkpoint = "facebook/dinov3-vitb16-pretrain-lvd1689m"

    def _load_embedder(self):
        if self.checkpoint.startswith("hf-hub:"):
            return _timm_cls_embedder(self.checkpoint), "ok"
        return _transformer_embedder(self.checkpoint, "cls"), "ok"


@register_metric("CLIP")
class CLIPMetric(_CosineEmbeddingMetric):
    spec = MetricSpec(
        name="CLIP",
        category="perceptual",
        higher_is_better=True,
        required_inputs=("rgb",),
        supports_optimization=False,
        assumptions="Cosine similarity of L2-normalized CLIP image embeddings using checkpoint preprocessing.",
        limitations="Trained for semantic image-text alignment; relatively insensitive to metric camera pose changes.",
    )
    default_checkpoint = "openai/clip-vit-base-patch32"

    def _load_embedder(self):
        return _transformer_embedder(self.checkpoint, "projected"), "ok"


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
        return _transformer_embedder(self.checkpoint, "projected"), "ok"


@register_metric("Clipstral", aliases=["Mistral Multimodal Embed"])
class ClipstralMetric(_CosineEmbeddingMetric):
    spec = MetricSpec(
        name="Clipstral",
        category="perceptual",
        higher_is_better=True,
        required_inputs=("rgb",),
        supports_optimization=False,
        assumptions="Cosine similarity of Mistral's normalized global image embeddings.",
        limitations="Contrastive retrieval training can favor semantic agreement over precise viewpoint alignment.",
    )
    default_checkpoint = "mistralai/Mistral-Multimodal-Embed-1B"
    default_revision = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"

    def __init__(self, checkpoint=None, revision=default_revision, image_size=224, **kwargs):
        super().__init__(checkpoint=checkpoint, **kwargs)
        self.revision = revision
        self.image_size = image_size

    def _load_embedder(self):
        torch, device = _require_torch()
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModel

        # T4 does not provide native BF16 support. FP32 uses the same precision
        # as the documented CPU path, avoiding unsupported BF16 kernels.
        native_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
        dtype = torch.bfloat16 if native_bf16 and torch.cuda.is_bf16_supported() else torch.float32
        self.cache_checkpoint = f"{self.checkpoint}@{self.revision}:{self.image_size}:keep_ratio:{dtype}"
        key = f"clipstral::{self.cache_checkpoint}::{device}"
        if key not in _MODEL_CACHE:
            options = {"revision": self.revision, "trust_remote_code": True}
            processor = AutoImageProcessor.from_pretrained(self.checkpoint, size=self.image_size, **options)
            model = AutoModel.from_pretrained(self.checkpoint, dtype=dtype, **options).eval()
            _MODEL_CACHE[key] = processor, model
        processor, model = _MODEL_CACHE[key]

        @torch.inference_mode()
        def encode(rgb):
            batches = []
            _activate_model(model, device)
            for start in range(0, len(rgb), 4):
                images = [Image.fromarray(img) for img in rgb[start:start + 4]]
                pixels = processor(images)["pixel_values"]
                pixels = [image.to(device=device, dtype=dtype) for image in pixels]
                features = model.get_image_features(pixels)
                batches.append(features.float().cpu().numpy())
            return np.concatenate(batches, axis=0)

        return encode, "ok"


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
            _MODEL_CACHE[key] = perception_metric.PerceptionEncoder("cpu", checkpoint=self.checkpoint)
        pe = _MODEL_CACHE[key]

        def run(rgb_u8: np.ndarray) -> np.ndarray:
            _activate_model(pe.model, device)
            pe.device = device
            t = _rgb_uint8_to_tensor(rgb_u8, torch, device)
            return pe.embed(t).detach().cpu().numpy()

        return run, "ok"
