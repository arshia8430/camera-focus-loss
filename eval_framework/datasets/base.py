"""Abstract dataset and scene interfaces supporting live-rendered and pre-rendered datasets."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class DatasetCapabilities:
    """Explicit modality flags advertised by each dataset adapter."""

    rgb: bool = True
    depth: bool = False
    instance_masks: bool = False
    points_3d: bool = False
    camera_params: bool = True
    live_render: bool = False
    optimization: bool = False
    differentiable_rgb: bool = False

    def unsupported_reasons(self) -> Dict[str, str]:
        reasons = {}
        if not self.rgb:
            reasons["rgb"] = "Dataset does not provide RGB views"
        if not self.depth:
            reasons["depth"] = "Dataset does not provide depth maps"
        if not self.instance_masks:
            reasons["instance_masks"] = "Dataset does not provide 2D instance masks"
        if not self.points_3d:
            reasons["points_3d"] = "Dataset does not provide 3D scene points"
        if not self.live_render:
            reasons["live_render"] = "Dataset uses pre-rendered views without a live renderer"
        if not self.optimization:
            reasons["optimization"] = "Dataset does not support iterative pose optimization"
        return reasons


class SceneHandle:
    """Unified handle for one scene, wrapping either a live renderer or pre-rendered samples."""

    def __init__(self, dataset_name: str, scene_id: Any, capabilities: DatasetCapabilities, unit: float = 1.0) -> None:
        self.dataset_name = dataset_name
        self.scene_id = scene_id
        self.capabilities = capabilities
        self.unit = float(unit)

    def points_3d(self, max_points: int = 512) -> Optional[Any]:
        return None

    def sample_gt(self, rng: np.random.Generator) -> Dict[str, Any]:
        raise NotImplementedError

    def sample_random_cams(self, rng: np.random.Generator, n: int, gt: Dict[str, Any]) -> Tuple[Dict[str, Any], np.ndarray]:
        raise NotImplementedError

    def sample_scaled_cams(self, rng: np.random.Generator, scales: np.ndarray, gt: Dict[str, Any]) -> Dict[str, Any]:
        """Generate one candidate at each requested proposal scale."""
        from experiments.perturbations import sample_scaled_cameras

        return sample_scaled_cameras(gt, rng, scales, self.unit)

    def cam_valid(self, cam: Dict[str, Any]) -> np.ndarray:
        raise NotImplementedError

    def render_rgb(self, cam: Dict[str, Any]) -> np.ndarray:
        """Return uint8 RGB images of shape (B, H, W, 3)."""
        raise NotImplementedError

    def render_rgb_with_validity(self, cam: Dict[str, Any]):
        """Return RGB and validity for a proposed batch, reusing a render when supported."""
        valid = np.asarray(self.cam_valid(cam), dtype=bool)
        if not valid.any():
            return None, valid
        indices = np.flatnonzero(valid).tolist()
        images = self.render_rgb({key: value[indices] for key, value in cam.items()})
        rgb = np.zeros((len(valid), *images.shape[1:]), dtype=images.dtype)
        rgb[valid] = images
        return rgb, valid

    def render_optimization_rgb(self, cam: Dict[str, Any]):
        """Return differentiable RGB in [0, 1], shaped (B, 3, H, W)."""
        raise NotImplementedError

    def cache_identity(self) -> Any:
        """Override when renderer or scene data can vary for the same scene ID."""
        return type(self).__module__, type(self).__qualname__, self.unit

    def render_metadata(self) -> Dict[str, Any]:
        return {}

    def release(self) -> None:
        """Release optional heavyweight scene data between protocol stages."""

    def render_masks(self, cam: Dict[str, Any]) -> Optional[np.ndarray]:
        """Return int32 instance masks of shape (B, H, W), or None if unsupported."""
        return None

    def render_depth(self, cam: Dict[str, Any]) -> Optional[np.ndarray]:
        """Return float32 depth maps (in metres) of shape (B, H, W), or None if unsupported."""
        return None

    def get_prerendered_pairs(self, rng: np.random.Generator, max_pairs: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """For static datasets without live rendering, return pre-rendered target/candidate pairs."""
        return None


class BaseDatasetAdapter:
    """Common interface for all dataset backends."""

    name: str = "base"
    description: str = ""

    def __init__(self, options, image_size: int = 224) -> None:
        self.options = options
        self.image_size = int(image_size)

    def check_available(self) -> Tuple[bool, str]:
        raise NotImplementedError

    def capabilities(self) -> DatasetCapabilities:
        raise NotImplementedError

    def scene_ids(self) -> List[Any]:
        return list(self.options.scenes)

    def load_scene(self, scene_id: Any) -> SceneHandle:
        raise NotImplementedError
