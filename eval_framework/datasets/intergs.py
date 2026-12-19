"""Extensible adapter for InteriorGS (InterGS) supporting pre-rendered pairs or a live renderer."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from eval_framework.datasets.base import BaseDatasetAdapter, DatasetCapabilities, SceneHandle
from eval_framework.registry import register_dataset


CAMERA_SIZE = 224  # Geometry losses use the repository's 224-pixel camera convention.


def read_camera(data, source_size):
    """Validate an OpenCV camera-to-world record and calibrate it to the benchmark grid."""
    if not isinstance(data, dict) or not {"K", "R", "t"} <= data.keys():
        raise ValueError("Camera record must contain K, R, and t")
    k, r, t = (np.array(data[key], dtype=np.float32) for key in ("K", "R", "t"))
    if k.shape != (3, 3) or r.shape != (3, 3) or t.shape != (3,) or not all(np.isfinite(v).all() for v in (k, r, t)):
        raise ValueError("Camera record requires finite K(3,3), R(3,3), and t(3)")
    if (k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1])
            or not np.allclose([k[0, 1], k[1, 0]], 0)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or np.linalg.det(r) <= 0):
        raise ValueError("Expected zero-skew positive pinhole intrinsics and a camera-to-world rotation")
    w, h = source_size
    if min(w, h) < 2:
        raise ValueError("Camera image size must be at least 2 by 2")
    scale = np.asarray([CAMERA_SIZE / w, CAMERA_SIZE / h], dtype=np.float32)
    k[:2] *= scale[:, None]
    k[:2, 2] += (scale - 1) / 2
    return {"K": k, "R": r, "t": t}


def _read_manifest(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("pairs"), list):
        raise ValueError(f"{path} must contain a pairs array")
    required = {"target_cam", "candidate_cam", "target_rgb", "candidate_rgb"}
    for pair in data["pairs"]:
        if not isinstance(pair, dict) or not required <= pair.keys():
            raise ValueError(f"Every pair in {path} needs target and candidate camera and RGB fields")
    return data


class InterGSPreRenderedSceneHandle(SceneHandle):
    """Scene handle backed by pre-rendered InteriorGS target/candidate pairs on disk."""

    def __init__(
        self,
        scene_id: Any,
        scene_dir: Path,
        manifest: Dict[str, Any],
        capabilities: DatasetCapabilities,
        image_size: int = 224,
    ) -> None:
        super().__init__(
            dataset_name="intergs",
            scene_id=scene_id,
            capabilities=capabilities,
            unit=float(manifest.get("unit", 1.0)),
        )
        self.scene_dir = scene_dir
        self.manifest = manifest
        self.image_size = int(image_size)
        if not np.isfinite(self.unit) or self.unit <= 0:
            raise ValueError("InteriorGS unit must be positive scene units per metre")

    def _load_rgb(self, rel_path: str):
        with Image.open(self.scene_dir / rel_path) as source:
            size = source.size
            rgb = source.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            return np.asarray(rgb, dtype=np.uint8), size

    def _load_mask(self, rel_path: str, rgb_size) -> np.ndarray:
        if rel_path.endswith(".npy"):
            arr = np.load(self.scene_dir / rel_path, allow_pickle=False)
        else:
            with Image.open(self.scene_dir / rel_path) as source:
                arr = np.asarray(source)
        if arr.shape != rgb_size[::-1] or arr.dtype.kind not in "iu":
            raise ValueError(f"{rel_path} must be an integer instance map aligned to its RGB image")
        if arr.min() < -1 or arr.max() > np.iinfo(np.int32).max:
            raise ValueError(f"{rel_path} contains IDs outside [-1, 2**31 - 1]")
        if arr.shape != (self.image_size, self.image_size):
            arr = np.asarray(
                Image.fromarray(arr.astype(np.int32)).resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
            )
        return arr.astype(np.int32)

    def points_3d(self, max_points=512):
        path = self.manifest.get("points_3d")
        if path is None:
            return None
        pts = np.load(self.scene_dir / path, allow_pickle=False)
        if pts.ndim != 2 or pts.shape[1] != 3 or not len(pts) or not np.isfinite(pts).all():
            raise ValueError("InteriorGS points_3d must be a nonempty finite (N,3) array")
        return pts[:max_points]

    def _load_depth(self, rel_path, rgb_size):
        arr = np.load(self.scene_dir / rel_path, allow_pickle=False)
        if arr.shape != rgb_size[::-1] or arr.dtype.kind not in "fiu":
            raise ValueError(f"{rel_path} must be an axial depth array in metres aligned to its RGB image")
        arr = np.where(np.isfinite(arr) & (arr > 0), arr, -1).astype(np.float32)
        return np.asarray(Image.fromarray(arr).resize((self.image_size, self.image_size), Image.Resampling.NEAREST))

    def get_prerendered_pairs(self, rng: np.random.Generator, max_pairs: Optional[int] = None) -> Optional[Dict[str, Any]]:
        pairs = list(self.manifest.get("pairs", []))
        if max_pairs is not None and len(pairs) > max_pairs:
            idx = rng.choice(len(pairs), size=max_pairs, replace=False)
            pairs = [pairs[int(i)] for i in sorted(idx)]
        if not pairs:
            return None

        out = {"scales": np.asarray([float(p.get("scale", np.nan)) for p in pairs], dtype=np.float32)}
        have_masks = ["target_mask" in p and "candidate_mask" in p for p in pairs]
        have_depth = ["target_depth" in p and "candidate_depth" in p for p in pairs]
        for side in ("target", "candidate"):
            images, sizes = zip(*(self._load_rgb(p[f"{side}_rgb"]) for p in pairs))
            cams = [read_camera(p[f"{side}_cam"], size) for p, size in zip(pairs, sizes)]
            out[f"{side}_cam"] = {k: np.stack([c[k] for c in cams]) for k in ("K", "R", "t")}
            out[f"{side}_rgb"] = np.stack(images)
            out[f"{side}_masks"] = np.stack([
                self._load_mask(p[f"{side}_mask"], size) if has_mask else
                np.full((self.image_size, self.image_size), -1, dtype=np.int32)
                for p, size, has_mask in zip(pairs, sizes, have_masks)
            ]) if any(have_masks) else None
            out[f"{side}_depth"] = np.stack([
                self._load_depth(p[f"{side}_depth"], size) if has_depth else
                np.full((self.image_size, self.image_size), -1, dtype=np.float32)
                for p, size, has_depth in zip(pairs, sizes, have_depth)
            ]) if any(have_depth) else None
        # A ranking compares camera candidates sharing a target within a scene.
        targets = out["target_cam"]
        keys = np.concatenate([targets["t"], targets["K"].reshape(len(pairs), -1),
                               targets["R"].reshape(len(pairs), -1)], axis=1)
        _, out["anchors"] = np.unique(keys, axis=0, return_inverse=True)
        labels = [p.get("similar", -1) for p in pairs]
        if any(label not in {-1, 0, 1} for label in labels):
            raise ValueError("InteriorGS similar labels must be 0, 1, or omitted")
        if any(label >= 0 for label in labels):
            out["reference_labels"] = np.asarray(labels, dtype=np.int32)
        return out


@register_dataset("intergs", aliases=["interiorgs", "interior-gs"])
class InterGSDatasetAdapter(BaseDatasetAdapter):
    """Flexible InteriorGS adapter supporting pre-rendered pairs or a pluggable live renderer.

    Expected pre-rendered layout:
        <root>/<scene_id>/pairs.json   with entries:
          {"target_cam": {K, R, t}, "candidate_cam": {K, R, t}, "target_rgb": "...", "candidate_rgb": "...", ...}
    Native scenes use compressed PLY via gsplat, or a supplied live-renderer factory.
    """

    name = "intergs"
    description = "InteriorGS dataset adapter (supports pre-rendered pairs or pluggable live GS renderer)."

    def __init__(self, options, image_size: int = 224, live_factory: Optional[Callable] = None) -> None:
        super().__init__(options, image_size=image_size)
        self.live_factory = live_factory

    def _root_path(self) -> Optional[Path]:
        if not self.options.root:
            return None
        root = Path(self.options.root)
        return root / self.options.split if (root / self.options.split).is_dir() else root

    def _mode(self, scene_dir):
        if self.options.mode != "live" and (scene_dir / "pairs.json").is_file():
            return "prerendered"
        if self.options.mode != "prerendered" and (scene_dir / "3dgs_compressed.ply").is_file():
            return "live"
        return None

    def check_available(self) -> Tuple[bool, str]:
        if self.live_factory is not None and self.options.mode != "prerendered":
            return True, "ok (custom live renderer)"
        root = self._root_path()
        if root is None:
            return False, "InteriorGS root is not configured (set dataset_options.intergs.root)"
        if not root.is_dir():
            return False, f"InteriorGS directory not found at '{root}'"
        modes = {self._mode(root / str(s)) for s in self.scene_ids()}
        if "prerendered" in modes:
            return True, "ok (exported pairs available)"
        if "live" in modes:
            from eval_framework.datasets.intergs_live import check_native_available

            return check_native_available()
        return False, f"No matching InteriorGS scenes under '{root}'"

    def capabilities(self) -> DatasetCapabilities:
        if self.live_factory is not None and self.options.mode != "prerendered":
            return DatasetCapabilities(
                rgb=True,
                depth=True,
                instance_masks=True,
                points_3d=True,
                camera_params=True,
                live_render=True,
                optimization=True,
            )
        root = self._root_path()
        modes = {self._mode(root / str(s)) for s in self.scene_ids()} if root is not None else set()
        manifests = []
        if root is not None:
            for sid in self.scene_ids():
                folder = root / str(sid)
                if self._mode(folder) == "prerendered":
                    try:
                        manifests.append(_read_manifest(folder / "pairs.json"))
                    except (OSError, ValueError):
                        continue
        has_masks = any("target_mask" in p and "candidate_mask" in p for data in manifests for p in data.get("pairs", []))
        live = "live" in modes
        return DatasetCapabilities(
            rgb=True,
            depth=live or any("target_depth" in p and "candidate_depth" in p
                              for data in manifests for p in data.get("pairs", [])),
            instance_masks=has_masks,
            points_3d=live or any("points_3d" in data for data in manifests),
            camera_params=True,
            live_render=live,
            optimization=live,
        )

    def scene_ids(self) -> List[Any]:
        if self.options.scenes:
            return list(self.options.scenes)
        root = self._root_path()
        if root is not None and root.is_dir():
            return sorted(p.name for p in root.iterdir() if p.is_dir() and self._mode(p))
        return []

    def load_scene(self, scene_id: Any) -> SceneHandle:
        if self.live_factory is not None and self.options.mode != "prerendered":
            return self.live_factory(scene_id, self.options, self.image_size)
        root = self._root_path()
        if root is None:
            raise FileNotFoundError("InteriorGS root is not configured")
        scene_dir = root / str(scene_id)
        mode = self._mode(scene_dir)
        if mode == "live":
            from eval_framework.datasets.intergs_live import InteriorGSLiveScene, check_native_available

            ok, reason = check_native_available()
            if not ok:
                raise ValueError(reason)
            return InteriorGSLiveScene(scene_id, scene_dir, self.image_size)
        if mode is None:
            raise FileNotFoundError(f"No {self.options.mode} data in {scene_dir}")
        manifest = _read_manifest(scene_dir / "pairs.json")
        pairs = manifest.get("pairs", [])
        if not pairs:
            raise ValueError(f"No exported pairs in {scene_dir}/pairs.json")
        return InterGSPreRenderedSceneHandle(
            scene_id=scene_id,
            scene_dir=scene_dir,
            manifest=manifest,
            capabilities=DatasetCapabilities(
                instance_masks=any("target_mask" in p and "candidate_mask" in p for p in pairs),
                depth=any("target_depth" in p and "candidate_depth" in p for p in pairs),
                points_3d="points_3d" in manifest,
            ),
            image_size=self.image_size,
        )
