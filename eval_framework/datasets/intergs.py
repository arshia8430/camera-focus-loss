"""Extensible adapter for InteriorGS (InterGS) supporting pre-rendered pairs or a live renderer."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from eval_framework.datasets.base import BaseDatasetAdapter, DatasetCapabilities, SceneHandle
from eval_framework.registry import register_dataset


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

    def _load_rgb(self, rel_path: str) -> np.ndarray:
        img = Image.open(self.scene_dir / rel_path).convert("RGB")
        if img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.uint8)

    def _load_mask(self, rel_path: str) -> np.ndarray:
        arr = np.load(self.scene_dir / rel_path) if rel_path.endswith(".npy") else np.asarray(Image.open(self.scene_dir / rel_path))
        if arr.shape[:2] != (self.image_size, self.image_size):
            arr = np.asarray(
                Image.fromarray(arr.astype(np.int32)).resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
            )
        return arr.astype(np.int32)

    def get_prerendered_pairs(self, rng: np.random.Generator, max_pairs: Optional[int] = None) -> Optional[Dict[str, Any]]:
        pairs = list(self.manifest.get("pairs", []))
        if max_pairs is not None and len(pairs) > max_pairs:
            idx = rng.choice(len(pairs), size=max_pairs, replace=False)
            pairs = [pairs[int(i)] for i in sorted(idx)]
        if not pairs:
            return None

        target_rgb = np.stack([self._load_rgb(p["target_rgb"]) for p in pairs])
        cand_rgb = np.stack([self._load_rgb(p["candidate_rgb"]) for p in pairs])
        has_masks = all("target_mask" in p and "candidate_mask" in p for p in pairs)
        target_masks = np.stack([self._load_mask(p["target_mask"]) for p in pairs]) if has_masks else None
        cand_masks = np.stack([self._load_mask(p["candidate_mask"]) for p in pairs]) if has_masks else None

        def stack_cam(key: str) -> Dict[str, np.ndarray]:
            return {
                "K": np.stack([np.asarray(p[key]["K"], dtype=np.float32) for p in pairs]),
                "R": np.stack([np.asarray(p[key]["R"], dtype=np.float32) for p in pairs]),
                "t": np.stack([np.asarray(p[key]["t"], dtype=np.float32) for p in pairs]),
            }

        return {
            "target_cam": stack_cam("target_cam"),
            "candidate_cam": stack_cam("candidate_cam"),
            "target_rgb": target_rgb,
            "candidate_rgb": cand_rgb,
            "target_masks": target_masks,
            "candidate_masks": cand_masks,
            "scales": np.asarray([float(p.get("scale", np.nan)) for p in pairs], dtype=np.float32),
        }


@register_dataset("intergs", aliases=["interiorgs", "interior-gs"])
class InterGSDatasetAdapter(BaseDatasetAdapter):
    """Flexible InteriorGS adapter supporting pre-rendered pairs or a pluggable live renderer.

    Expected pre-rendered layout (once integrated):
        <root>/<scene_id>/pairs.json   with entries:
          {"target_cam": {K, R, t}, "candidate_cam": {K, R, t}, "target_rgb": "...", "candidate_rgb": "...", ...}
    Or pass a custom live-renderer factory when registering/subclassing once InteriorGS rendering is added.
    """

    name = "intergs"
    description = "InteriorGS dataset adapter (supports pre-rendered pairs or pluggable live GS renderer)."

    def __init__(self, options, image_size: int = 224, live_factory: Optional[Callable] = None) -> None:
        super().__init__(options, image_size=image_size)
        self.live_factory = live_factory

    def _root_path(self) -> Optional[Path]:
        return Path(self.options.root) if self.options.root else None

    def check_available(self) -> Tuple[bool, str]:
        if self.live_factory is not None:
            return True, "ok (custom live renderer)"
        root = self._root_path()
        if root is None:
            return False, "InteriorGS root is not configured (set dataset_options.intergs.root once integrated)"
        if not root.exists():
            return False, f"InteriorGS directory not found at '{root}'"
        scene_dirs = [p for p in root.iterdir() if p.is_dir() and (p / "pairs.json").is_file()]
        if not scene_dirs:
            return False, f"No InteriorGS scenes with pairs.json found under '{root}'"
        return True, "ok (pre-rendered)"

    def capabilities(self) -> DatasetCapabilities:
        if self.live_factory is not None:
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
        has_masks = False
        if root is not None and root.exists():
            for p in root.iterdir():
                mf = p / "pairs.json"
                if mf.is_file():
                    data = json.loads(mf.read_text(encoding="utf-8"))
                    pairs = data.get("pairs", [])
                    has_masks = bool(pairs) and all("target_mask" in x and "candidate_mask" in x for x in pairs)
                    break
        return DatasetCapabilities(
            rgb=True,
            depth=False,
            instance_masks=has_masks,
            points_3d=False,
            camera_params=True,
            live_render=False,
            optimization=False,
        )

    def scene_ids(self) -> List[Any]:
        if self.options.scenes:
            root = self._root_path()
            if root is None or not root.exists():
                return list(self.options.scenes)
            available = [s for s in self.options.scenes if (root / str(s) / "pairs.json").is_file()]
            if available:
                return available
        root = self._root_path()
        if root is not None and root.exists():
            return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "pairs.json").is_file())
        return []

    def load_scene(self, scene_id: Any) -> SceneHandle:
        if self.live_factory is not None:
            return self.live_factory(scene_id, self.options, self.image_size)
        root = self._root_path()
        if root is None:
            raise FileNotFoundError("InteriorGS root is not configured")
        scene_dir = root / str(scene_id)
        manifest = json.loads((scene_dir / "pairs.json").read_text(encoding="utf-8"))
        return InterGSPreRenderedSceneHandle(
            scene_id=scene_id,
            scene_dir=scene_dir,
            manifest=manifest,
            capabilities=self.capabilities(),
            image_size=self.image_size,
        )
