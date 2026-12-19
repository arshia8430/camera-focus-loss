"""Frozen Perception Encoder features for RGB view comparison."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from PIL import Image

PE_CHECKPOINT = "PE-Core-B16-224"


class PerceptionEncoder:
    def __init__(self, device, checkpoint=PE_CHECKPOINT):
        try:
            from core.vision_encoder.pe import CLIP
            from core.vision_encoder.transforms import get_image_transform
        except ModuleNotFoundError as exc:
            if exc.name not in {"core", "core.vision_encoder"}:
                raise
            raise ModuleNotFoundError("Install Meta's perception_models package to enable PE scoring") from exc

        self.device = torch.device(device)
        self.model = CLIP.from_config(checkpoint, pretrained=True).to(self.device).eval()
        self.preprocess = get_image_transform(self.model.image_size)

    @torch.inference_mode()
    def embed(self, images, batch_size=16):
        """Return unit image embeddings for RGB tensors of shape (N, 3, H, W) in [0, 1]."""
        embeddings = []
        for batch in images.split(batch_size):
            pixels = (batch.detach().cpu().clamp(0, 1) * 255).round().byte()
            inputs = torch.stack([
                self.preprocess(Image.fromarray(image.permute(1, 2, 0).numpy()))
                for image in pixels
            ]).to(self.device)
            amp = torch.autocast("cuda") if self.device.type == "cuda" else nullcontext()
            with amp:
                features = self.model.encode_image(inputs)
            embeddings.append(F.normalize(features.float(), dim=-1))
        return torch.cat(embeddings)
