"""Dataset adapter for the procedural indoor room renderer (`synth_scene.py`)."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from eval_framework.datasets.base import BaseDatasetAdapter, DatasetCapabilities, SceneHandle
from eval_framework.datasets.mesh_views import mesh_source_identity, render_soft_rgb, resize_view_tensor
from eval_framework.registry import register_dataset


class SynthSceneHandle(SceneHandle):
    """Wraps a `synth_scene` dictionary with the unified SceneHandle API."""

    def __init__(self, scene_id: Any, capabilities: DatasetCapabilities, image_size: int = 224) -> None:
        super().__init__(dataset_name="synth", scene_id=scene_id, capabilities=capabilities)
        self.image_size = image_size

    @property
    def sc(self):
        from synth_scene import make_scene

        # The renderer already maintains a two-scene LRU cache. Keeping a
        # separate GPU mesh in every handle defeats that memory bound.
        try:
            scene = make_scene(int(self.scene_id))
        except RuntimeError as exc:
            if str(exc).startswith(("no free camera positions", "synthetic scene")):
                raise ValueError(f"Unable to build synthetic scene {self.scene_id}: {exc}") from exc
            raise
        self.unit = float(scene["unit"])
        return scene

    def cache_identity(self):
        from synth_scene import __file__ as source

        return super().cache_identity(), mesh_source_identity(source)

    def points_3d(self, max_points: int = 512):
        return self.sc["pts"][:max_points]

    def sample_gt(self, rng: np.random.Generator) -> Dict[str, Any]:
        from synth_scene import sample_gt

        try:
            return sample_gt(rng, self.sc)
        except RuntimeError as exc:
            if str(exc).startswith("no valid GT camera"):
                raise ValueError(str(exc)) from exc
            raise

    def sample_random_cams(self, rng: np.random.Generator, n: int, gt: Dict[str, Any]):
        from synth_scene import sample_random_cams

        return sample_random_cams(rng, n, gt, self.sc)

    def sample_scaled_cams(self, rng: np.random.Generator, scales: np.ndarray, gt: Dict[str, Any]) -> Dict[str, Any]:
        from synth_scene import sample_random_cams

        return sample_random_cams(rng, len(scales), gt, self.sc, scales=scales)[0]

    def cam_valid(self, cam: Dict[str, Any]) -> np.ndarray:
        from synth_scene import cam_valid

        return cam_valid(cam, self.sc).detach().cpu().numpy().astype(bool)

    def render_rgb(self, cam: Dict[str, Any]) -> np.ndarray:
        from synth_scene import render_batch

        rgb, _ = render_batch(self.sc["mesh"], cam)
        rgb = resize_view_tensor(rgb, self.image_size, "bilinear")
        return rgb.permute(0, 2, 3, 1).mul(255.0).round().clamp(0, 255).byte().cpu().numpy()

    def render_optimization_rgb(self, cam):
        from synth_scene import _renderer, to_p3d

        return render_soft_rgb(self.sc["mesh"], cam, self.image_size, to_p3d, _renderer)

    def render_masks(self, cam: Dict[str, Any]) -> Optional[np.ndarray]:
        from synth_scene import render_instances

        masks = render_instances(self.sc, cam)
        return resize_view_tensor(masks[:, None], self.image_size, "nearest-exact")[:, 0].cpu().numpy().astype(np.int32)

    def render_depth(self, cam: Dict[str, Any]) -> Optional[np.ndarray]:
        from pytorch3d.structures import Meshes
        from synth_scene import _renderer, _safe_bs, to_p3d
        from utils import idx_cams, n_cams
        import torch

        mesh = self.sc["mesh"]
        geom = Meshes([mesh.verts_packed()], [mesh.faces_packed()])
        bs = _safe_bs(geom, 32, textured=False)
        depths = []
        with torch.no_grad():
            for i in range(0, n_cams(cam), bs):
                batch = idx_cams(cam, slice(i, i + bs))
                z = _renderer.rasterizer(geom.extend(n_cams(batch)), cameras=to_p3d(batch)).zbuf[..., 0]
                depths.append(z / self.unit)
        depth = torch.cat(depths, dim=0)
        return resize_view_tensor(depth[:, None], self.image_size, "nearest-exact")[:, 0].cpu().numpy()


@register_dataset("synth", aliases=["synthetic", "synth_scene", "procedural"])
class SynthDatasetAdapter(BaseDatasetAdapter):
    """Procedural indoor rooms (`synth_scene.py`) with RGB, depth, 3D points, and instance masks."""

    name = "synth"
    description = "Procedural indoor rooms with furniture, clutter, and exact 2D instance masks."

    def check_available(self) -> Tuple[bool, str]:
        try:
            import torch  # noqa: F401
            import pytorch3d  # noqa: F401
            if not torch.cuda.is_available():
                return False, "synth_scene requires a CUDA GPU (torch.cuda.is_available() is False)"
            import synth_scene  # noqa: F401
            return True, "ok"
        except Exception as exc:
            return False, f"synth_scene unavailable: {type(exc).__name__}: {exc}"

    def capabilities(self) -> DatasetCapabilities:
        return DatasetCapabilities(
            rgb=True,
            depth=True,
            instance_masks=True,
            points_3d=True,
            camera_params=True,
            live_render=True,
            optimization=True,
            differentiable_rgb=True,
        )

    def load_scene(self, scene_id: Any) -> SceneHandle:
        return SynthSceneHandle(scene_id=int(scene_id), capabilities=self.capabilities(), image_size=self.image_size)
