"""Dataset adapter for HSSD-hab indoor houses (`scene.py`)."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from eval_framework.datasets.base import BaseDatasetAdapter, DatasetCapabilities, SceneHandle
from eval_framework.datasets.mesh_views import mesh_source_identity, render_soft_rgb, resize_view_tensor
from eval_framework.registry import register_dataset


class HSSDSceneHandle(SceneHandle):
    """Wraps an HSSD `scene.py` scene dictionary with the unified SceneHandle API."""

    def __init__(self, scene_id: Any, capabilities: DatasetCapabilities, image_size: int = 224, root=None) -> None:
        super().__init__(dataset_name="hssd", scene_id=scene_id, capabilities=capabilities)
        self.image_size = image_size
        self.root = root

    @property
    def sc(self):
        from scene import make_scene, set_hssd_root

        if self.root is not None:
            set_hssd_root(self.root)

        sc = make_scene(int(self.scene_id))
        self.unit = float(sc["unit"])
        return sc

    def cache_identity(self):
        import scene

        sid = self.sc["hssd_id"]
        return super().cache_identity(), sid, scene.CAM_MODE, str(scene.HSSD_ROOT), mesh_source_identity(scene.__file__)

    def points_3d(self, max_points: int = 512):
        return self.sc["pts"][:max_points]

    def sample_gt(self, rng: np.random.Generator) -> Dict[str, Any]:
        from scene import sample_gt

        sc = self.sc
        for _ in range(100):
            cam = sample_gt(rng, sc)
            if self.cam_valid(cam).all():
                return cam
        raise ValueError(f"No valid target camera for HSSD scene {self.scene_id}")

    def sample_random_cams(self, rng: np.random.Generator, n: int, gt: Dict[str, Any]):
        from scene import sample_random_cams

        return sample_random_cams(rng, n, gt, self.sc)

    def sample_scaled_cams(self, rng: np.random.Generator, scales: np.ndarray, gt: Dict[str, Any]) -> Dict[str, Any]:
        from scene import sample_random_cams

        return sample_random_cams(rng, len(scales), gt, self.sc, scales=scales)[0]

    def cam_valid(self, cam: Dict[str, Any]) -> np.ndarray:
        import torch
        from scene import _pre_ok

        ok = _pre_ok(cam, self.sc)
        return ok.detach().cpu().numpy().astype(bool) if torch.is_tensor(ok) else np.asarray(ok, dtype=bool)

    def render_rgb(self, cam: Dict[str, Any]) -> np.ndarray:
        from scene import render_batch

        rgb, _ = render_batch(self.sc["mesh"], cam)
        rgb = resize_view_tensor(rgb, self.image_size, "bilinear")
        return rgb.permute(0, 2, 3, 1).mul(255.0).round().clamp(0, 255).byte().cpu().numpy()

    def render_optimization_rgb(self, cam):
        from scene import renderer, to_p3d

        return render_soft_rgb(self.sc["mesh"], cam, self.image_size, to_p3d, renderer)

    def _render_geometry(self, cam, field):
        import torch
        from pytorch3d.structures import Meshes
        from scene import _safe_bs, renderer, to_p3d
        from utils import idx_cams, n_cams

        sc = self.sc
        mesh = sc["mesh"]
        geom = Meshes([mesh.verts_packed()], [mesh.faces_packed()])
        labels = sc["face_instances"]
        bs = _safe_bs(geom, 16, textured=False)
        views = []
        with torch.no_grad():
            for i in range(0, n_cams(cam), bs):
                batch = idx_cams(cam, slice(i, i + bs))
                fragments = renderer.rasterizer(geom.extend(n_cams(batch)), cameras=to_p3d(batch))
                if field == "depth":
                    views.append(fragments.zbuf[..., 0] / self.unit)
                else:
                    face = fragments.pix_to_face[..., 0]
                    views.append(torch.where(face >= 0, labels[face.clamp_min(0) % len(labels)], 0))
        return resize_view_tensor(torch.cat(views)[:, None], self.image_size, "nearest-exact")[:, 0].cpu().numpy()

    def render_depth(self, cam: Dict[str, Any]) -> Optional[np.ndarray]:
        return self._render_geometry(cam, "depth")

    def render_masks(self, cam: Dict[str, Any]) -> Optional[np.ndarray]:
        return self._render_geometry(cam, "masks")


@register_dataset("hssd", aliases=["hssd-hab"])
class HSSDDatasetAdapter(BaseDatasetAdapter):
    """HSSD indoor houses with RGB, depth, surface points and stable object instance IDs."""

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
            instance_masks=True,
            points_3d=True,
            camera_params=True,
            live_render=True,
            optimization=True,
            differentiable_rgb=True,
        )

    def load_scene(self, scene_id: Any) -> SceneHandle:
        return HSSDSceneHandle(scene_id=int(scene_id), capabilities=self.capabilities(), image_size=self.image_size,
                               root=self.options.root)
