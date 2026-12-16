"""Dataset adapter for HSSD-hab indoor houses (`scene.py`)."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from eval_framework.datasets.base import BaseDatasetAdapter, DatasetCapabilities, SceneHandle
from eval_framework.registry import register_dataset


class HSSDSceneHandle(SceneHandle):
    """Wraps an HSSD `scene.py` scene dictionary with the unified SceneHandle API."""

    def __init__(self, scene_id: Any, sc: Dict[str, Any], capabilities: DatasetCapabilities) -> None:
        super().__init__(dataset_name="hssd", scene_id=scene_id, capabilities=capabilities, unit=float(sc["unit"]))
        self.sc = sc

    def points_3d(self, max_points: int = 512):
        return self.sc["pts"][:max_points]

    def sample_gt(self, rng: np.random.Generator) -> Dict[str, Any]:
        from scene import sample_gt

        return sample_gt(rng, self.sc)

    def sample_random_cams(self, rng: np.random.Generator, n: int, gt: Dict[str, Any]):
        from scene import sample_random_cams

        return sample_random_cams(rng, n, gt, self.sc)

    def cam_valid(self, cam: Dict[str, Any]) -> np.ndarray:
        import torch
        from scene import _pre_ok

        ok = _pre_ok(cam, self.sc)
        return ok.detach().cpu().numpy().astype(bool) if torch.is_tensor(ok) else np.asarray(ok, dtype=bool)

    def render_rgb(self, cam: Dict[str, Any]) -> np.ndarray:
        from scene import render_batch

        rgb, _ = render_batch(self.sc["mesh"], cam)
        return rgb.permute(0, 2, 3, 1).mul(255.0).round().clamp(0, 255).byte().cpu().numpy()

    def render_depth(self, cam: Dict[str, Any]) -> Optional[np.ndarray]:
        import torch
        from scene import _safe_bs, renderer, to_p3d
        from utils import idx_cams, n_cams

        mesh = self.sc["mesh"]
        bs = _safe_bs(mesh, 16)
        depths = []
        with torch.no_grad():
            for i in range(0, n_cams(cam), bs):
                batch = idx_cams(cam, slice(i, i + bs))
                z = renderer.rasterizer(mesh.extend(n_cams(batch)), cameras=to_p3d(batch)).zbuf[..., 0]
                depths.append(z / self.unit)
        return torch.cat(depths, dim=0).cpu().numpy().astype(np.float32)


@register_dataset("hssd", aliases=["hssd-hab"])
class HSSDDatasetAdapter(BaseDatasetAdapter):
    """HSSD indoor houses (`scene.py`) with RGB, depth, and 3D points (no instance masks yet)."""

    name = "hssd"
    description = "HSSD-hab indoor house meshes rendered via PyTorch3D."

    def check_available(self) -> Tuple[bool, str]:
        try:
            import torch  # noqa: F401
            import pytorch3d  # noqa: F401
            if not torch.cuda.is_available():
                return False, "HSSD rendering requires a CUDA GPU (torch.cuda.is_available() is False)"
            import trimesh  # noqa: F401
            import huggingface_hub  # noqa: F401
            import scene  # noqa: F401
            return True, "ok"
        except Exception as exc:
            return False, f"HSSD dataset adapter unavailable: {type(exc).__name__}: {exc}"

    def capabilities(self) -> DatasetCapabilities:
        return DatasetCapabilities(
            rgb=True,
            depth=True,
            instance_masks=False,
            points_3d=True,
            camera_params=True,
            live_render=True,
            optimization=True,
        )

    def load_scene(self, scene_id: Any) -> SceneHandle:
        from scene import make_scene

        sc = make_scene(int(scene_id))
        return HSSDSceneHandle(scene_id=int(scene_id), sc=sc, capabilities=self.capabilities())
