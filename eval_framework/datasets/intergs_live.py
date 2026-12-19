"""Native InteriorGS rendering from compressed Gaussian splats."""

import json
from pathlib import Path

import numpy as np

from eval_framework.datasets.base import DatasetCapabilities, SceneHandle
from eval_framework.datasets.intergs import CAMERA_SIZE, read_camera


def check_native_available():
    try:
        import torch

        if not torch.cuda.is_available():
            return False, "Native InteriorGS rendering requires a CUDA GPU"
        from gsplat import rasterization
        from gsply import plyread
    except (ImportError, OSError) as exc:
        return False, f"Native InteriorGS requires gsplat and gsply: {exc}"
    return True, "ok (native Gaussian splats)"


def _batches(cameras):
    return {key: np.stack([cam[key] for cam in cameras]) for key in ("K", "R", "t")}


class InteriorGSLiveScene(SceneHandle):
    """Render a native scene in metres using InteriorGS's Z-up world coordinates."""

    def __init__(self, scene_id, scene_dir, image_size):
        super().__init__("intergs", scene_id, DatasetCapabilities(
            depth=True, points_3d=True, live_render=True, optimization=True,
        ))
        self.scene_dir = Path(scene_dir)
        self.image_size = image_size
        self.source = self.scene_dir / "3dgs_compressed.ply"
        anchor_file = self.scene_dir / "cameras.json"
        structure_file = self.scene_dir / "structure.json"
        self.anchors = []
        self.rooms = []
        if anchor_file.is_file():
            data = json.loads(anchor_file.read_text(encoding="utf-8"))
            size = data.get("image_size", [CAMERA_SIZE, CAMERA_SIZE])
            self.anchors = [read_camera(camera, camera.get("image_size", size)) for camera in data["cameras"]]
        if not self.anchors and structure_file.is_file():
            for room in json.loads(structure_file.read_text(encoding="utf-8")).get("rooms", []):
                xy = np.asarray([[p["x"], p["y"]] if isinstance(p, dict) else p[:2]
                                 for p in room.get("profile", [])], dtype=np.float64)
                if len(xy) >= 3 and np.isfinite(xy).all() and (np.ptp(xy, axis=0) > 0.3).all():
                    self.rooms.append(xy)
        if not self.rooms and not self.anchors:
            raise ValueError(f"{scene_id} needs floorplan room profiles or cameras.json")
        self._data = None

    def cache_identity(self):
        stat = self.source.stat()
        return super().cache_identity(), str(self.source.resolve()), stat.st_size, stat.st_mtime_ns

    def release(self):
        self._data = None

    def _splats(self):
        if self._data is None:
            import torch
            from gsply import plyread

            gs = plyread(self.source)
            if gs is None or not len(gs.means):
                raise ValueError(f"Unable to decode Gaussian splats from {self.source}")
            gs.denormalize()
            colors = gs.sh0[:, None, :]
            if gs.shN is not None and gs.shN.size:
                colors = np.concatenate([colors, gs.shN], axis=1)
            self.sh_degree = int(np.sqrt(colors.shape[1])) - 1
            self._data = tuple(torch.as_tensor(v, dtype=torch.float32, device="cuda").contiguous()
                               for v in (gs.means, gs.quats, gs.scales, gs.opacities.reshape(-1), colors))
        return self._data

    def points_3d(self, max_points=512):
        import torch

        means, _, _, opacity, _ = self._splats()
        # Use scene-wide Gaussian centers, ignoring effectively transparent splats.
        eligible = torch.nonzero(opacity >= 0.05, as_tuple=True)[0]
        if not len(eligible):
            return None
        idx = torch.linspace(0, len(eligible) - 1, min(len(eligible), max_points), device=means.device).long()
        return means[eligible[idx]]

    def sample_gt(self, rng):
        from matplotlib.path import Path as Polygon

        if self.anchors:
            candidates = _batches([self.anchors[i] for i in rng.permutation(len(self.anchors))])
            valid = np.flatnonzero(self.cam_valid(candidates))
            if len(valid):
                return {k: v[valid[0]:valid[0] + 1] for k, v in candidates.items()}
        for i in rng.permutation(len(self.rooms)):
            room = self.rooms[i]
            points = rng.uniform(room.min(0), room.max(0), (64, 2))
            polygon = Polygon(np.vstack([room, room[0]]), closed=True)
            points = points[polygon.contains_points(points)][:12]
            if not len(points):
                continue
            cameras = []
            for xy in points:
                yaw, pitch = rng.uniform(-np.pi, np.pi), rng.uniform(-0.2, 0.1)
                forward = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
                right = np.array([np.sin(yaw), -np.cos(yaw), 0])
                down = np.cross(forward, right)
                focal = CAMERA_SIZE / (2 * np.tan(np.deg2rad(70) / 2))
                k = [[focal, 0, CAMERA_SIZE / 2], [0, focal, CAMERA_SIZE / 2], [0, 0, 1]]
                cameras.append({"K": k, "R": np.stack([right, down, forward], axis=1), "t": [*xy, 1.5]})
            candidates = _batches(cameras)
            valid = np.flatnonzero(self.cam_valid(candidates))
            if len(valid):
                return {k: v[valid[0]:valid[0] + 1].astype(np.float32) for k, v in candidates.items()}
        raise ValueError(f"No valid target views for InteriorGS scene {self.scene_id}")

    def _render(self, cam, size, mode):
        import torch
        from gsplat import rasterization

        data = self._splats()
        device = data[0].device
        cam = {key: torch.as_tensor(cam[key], dtype=torch.float32, device=device) for key in ("K", "R", "t")}
        rotation = cam["R"].transpose(-1, -2)
        view = torch.eye(4, device=rotation.device).repeat(len(rotation), 1, 1)
        view[:, :3, :3] = rotation
        view[:, :3, 3:] = -rotation @ cam["t"][..., None]
        intrinsics = cam["K"].clone()
        scale = size / CAMERA_SIZE
        intrinsics[:, :2] *= scale
        intrinsics[:, :2, 2] += (scale - 1) / 2
        images, alphas = [], []
        with torch.no_grad():
            for p, k in zip(view.split(4), intrinsics.split(4)):
                pixels, coverage, _ = rasterization(
                    *data, p, k, size, size, sh_degree=self.sh_degree, render_mode=mode,
                    near_plane=0.03, radius_clip=0.5,
                )
                images.append(pixels)
                alphas.append(coverage)
        return torch.cat(images), torch.cat(alphas)

    def cam_valid(self, cam):
        depth, alpha = self._render(cam, 64, "ED")
        seen = alpha[..., 0] > 0.5
        close = (depth[..., 0] < 0.25) & seen
        return ((seen.float().mean((1, 2)) >= 0.7) & (close.float().mean((1, 2)) <= 0.1)).cpu().numpy()

    def render_rgb(self, cam):
        rgb, alpha = self._render(cam, self.image_size, "RGB")
        rgb = rgb + 0.5 * (1 - alpha)
        return rgb.clamp(0, 1).mul(255).round().byte().cpu().numpy()

    def render_depth(self, cam):
        depth, alpha = self._render(cam, self.image_size, "ED")
        return depth[..., 0].masked_fill(alpha[..., 0] <= 0.5, -1).cpu().numpy()
