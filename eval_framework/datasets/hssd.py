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
        self._cpu_scene = None
        self._gpu_scene = None
        self.raster_settings = None

    @property
    def sc(self):
        import sys
        import torch
        from scene import make_scene, set_hssd_root, configure_framework_rasterizer
        from config import dev
        from eval_framework.metrics.perceptual import release_perceptual_gpu

        if self.root is not None:
            set_hssd_root(self.root)

        if self._gpu_scene is None:
            release_perceptual_gpu()
            # Drop GPU scenes left in the legacy renderer caches before loading
            # a house. Host copies avoid reassembling houses for each tuning trial.
            synth = sys.modules.get("synth_scene")
            if synth is not None:
                synth.make_scene.cache_clear()
            make_scene.cache_clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if self._cpu_scene is None:
                try:
                    built = make_scene(int(self.scene_id), assemble_on_cpu=True)
                    self._cpu_scene = {
                        key: value.to("cpu") if key == "mesh" else
                        value.detach().cpu().clone() if torch.is_tensor(value) else value
                        for key, value in built.items()
                    }
                    self._gpu_scene = built
                finally:
                    make_scene.cache_clear()
            else:
                self._gpu_scene = {
                    key: value.to(dev) if key == "mesh" or torch.is_tensor(value) else value
                    for key, value in self._cpu_scene.items()
                }
            self.raster_settings = configure_framework_rasterizer(self._gpu_scene["mesh"])
        sc = self._gpu_scene
        self.unit = float(sc["unit"])
        return sc

    def release(self):
        import torch
        from eval_framework.metrics.perceptual import release_perceptual_gpu

        self._gpu_scene = None
        release_perceptual_gpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def cache_identity(self):
        import scene

        sid = self.sc["hssd_id"]
        return (super().cache_identity(), sid, scene.CAM_MODE, str(scene.HSSD_ROOT),
                mesh_source_identity(scene.__file__), self.raster_settings)

    def render_metadata(self):
        return {"hssd_id": self._cpu_scene["hssd_id"] if self._cpu_scene is not None else None,
                "rasterizer": self.raster_settings, "mesh_assembly_device": "cpu"}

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

    def render_rgb_with_validity(self, cam):
        """Reuse the hard rasterization for both the guard RGB and depth validity."""
        import torch
        from scene import CAM_MODE, MIN_VIS, depth_validity, renderer, to_p3d, visible_frac
        from utils import idx_cams, n_cams

        sc = self.sc
        mesh = sc["mesh"]
        images = np.zeros((n_cams(cam), self.image_size, self.image_size, 3), dtype=np.uint8)
        valid = np.zeros(n_cams(cam), dtype=bool)
        with torch.no_grad():
            for i in range(n_cams(cam)):
                batch = idx_cams(cam, slice(i, i + 1))
                camera = to_p3d(batch)
                fragments = renderer.rasterizer(mesh, cameras=camera)
                ok = (visible_frac(batch, sc["pts"]) >= MIN_VIS if CAM_MODE == "orbit"
                      else depth_validity(fragments.zbuf[..., 0], self.unit))
                valid[i] = bool(ok[0])
                if valid[i]:
                    rgb = renderer.shader(fragments, mesh, cameras=camera)[..., :3].permute(0, 3, 1, 2)
                    rgb = resize_view_tensor(rgb.clamp(0, 1), self.image_size, "bilinear")
                    images[i] = rgb[0].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().cpu().numpy()
        return images, valid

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
                fragments = renderer.rasterizer(geom if n_cams(batch) == 1 else geom.extend(n_cams(batch)), cameras=to_p3d(batch))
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
