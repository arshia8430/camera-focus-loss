"""Comprehensive CPU unit and end-to-end tests for `eval_framework` and `experiments`."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image
import pytest

from eval_framework.cache import CacheManager
from eval_framework.config import DatasetOptions, EvalConfig, load_config, save_config
from eval_framework.datasets.base import BaseDatasetAdapter, DatasetCapabilities, SceneHandle
from eval_framework.datasets.intergs import InterGSDatasetAdapter
from eval_framework.evaluation import (
    compute_correlation_matrix,
    compute_ranking_table,
    compute_roc_curve,
    detect_outliers_and_disagreements,
    summarize_distributions,
    summarize_sensitivity,
    summarize_separability,
)
from eval_framework.metrics import build_selected_metrics
from eval_framework.metrics.base import MetricContext
from eval_framework.metrics.image import compute_mse, compute_msssim, compute_psnr, compute_ssim
from eval_framework.metrics.region import instance_boundary_fscore
from eval_framework.pipeline import run_pipeline
from eval_framework.registry import METRIC_REGISTRY
from experiments.perturbations import (
    apply_focal_sweep,
    apply_rotation_sweep,
    apply_translation_sweep,
    compute_pose_errors_np,
    label_separability_pairs,
)


class _MockSceneHandle(SceneHandle):
    """Deterministic CPU mock scene rendering pose-dependent synthetic RGB & instance masks."""

    def __init__(self, scene_id: int, img_size: int = 64) -> None:
        caps = DatasetCapabilities(
            rgb=True,
            depth=False,
            instance_masks=True,
            points_3d=True,
            camera_params=True,
            live_render=True,
            optimization=False,
        )
        super().__init__("mock_synth", scene_id, caps, unit=1.0)
        self.img_size = img_size

    def points_3d(self, max_points: int = 512):
        rng = np.random.default_rng(100 + int(self.scene_id))
        return rng.uniform(-1.0, 1.0, size=(min(64, max_points), 3)).astype(np.float32)

    def sample_gt(self, rng: np.random.Generator) -> Dict[str, Any]:
        f = float(self.img_size)
        c = self.img_size / 2.0
        K = np.array([[[f, 0.0, c], [0.0, f, c], [0.0, 0.0, 1.0]]], dtype=np.float32)
        R = np.eye(3, dtype=np.float32)[None]
        t = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        return {"K": K, "R": R, "t": t}

    def sample_random_cams(self, rng: np.random.Generator, n: int, gt: Dict[str, Any]):
        scales = rng.uniform(0.05, 1.0, size=n).astype(np.float32)
        cams = []
        for s in scales:
            if s < 0.3:
                cam = apply_translation_sweep(gt, 1.0, [float(s * 0.25)], axis="right")
            elif s < 0.7:
                cam = apply_rotation_sweep(gt, [float(s * 20.0)], axis="yaw")
            else:
                c1 = apply_rotation_sweep(gt, [float(s * 45.0)], axis="yaw")
                c2 = apply_translation_sweep(c1, 1.0, [float(-s * 1.3)], axis="right")
                cam = apply_focal_sweep(c2, [float(0.75 + 0.5 * (s - 0.7))])
            cams.append(cam)
        out = {k: np.concatenate([c[k] for c in cams], axis=0) for k in ("K", "R", "t")}
        return out, scales

    def cam_valid(self, cam: Dict[str, Any]) -> np.ndarray:
        return np.ones(len(cam["t"]), dtype=bool)

    def _draw(self, cam: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        n = len(cam["t"])
        h = w = self.img_size
        rgbs = np.zeros((n, h, w, 3), dtype=np.uint8)
        masks = np.zeros((n, h, w), dtype=np.int32)
        yy, xx = np.mgrid[0:h, 0:w]
        for i in range(n):
            # Project simple pose-dependent shift & box size from camera center, yaw, and focal length.
            fwd = cam["R"][i, :, 2]
            yaw_shift = float(fwd[0]) * 28.0
            trans_shift = -float(cam["t"][i, 0]) * 20.0
            f_ratio = float(cam["K"][i, 0, 0]) / float(h)
            cx = int(round(w / 2.0 + yaw_shift + trans_shift))
            cy = int(round(h / 2.0 - float(cam["t"][i, 1]) * 12.0))
            half = max(4, int(round(14 * f_ratio)))

            bg = np.stack(
                [
                    np.clip(30 + xx * 1.5, 0, 255),
                    np.clip(40 + yy * 1.2, 0, 255),
                    np.full_like(xx, 60),
                ],
                axis=-1,
            ).astype(np.uint8)
            in_box = (np.abs(xx - cx) <= half) & (np.abs(yy - cy) <= half)
            bg[in_box] = np.array([220, 90, 50], dtype=np.uint8)
            masks[i][in_box] = 1
            in_box2 = (np.abs(xx - (cx - 12)) <= max(3, half // 2)) & (np.abs(yy - (cy + 10)) <= max(3, half // 2))
            bg[in_box2] = np.array([60, 200, 140], dtype=np.uint8)
            masks[i][in_box2] = 2
            rgbs[i] = bg
        return rgbs, masks

    def render_rgb(self, cam: Dict[str, Any]) -> np.ndarray:
        return self._draw(cam)[0]

    def render_masks(self, cam: Dict[str, Any]) -> np.ndarray:
        return self._draw(cam)[1]


class _MockAdapter(BaseDatasetAdapter):
    name = "mock_synth"

    def check_available(self):
        return True, "ok (mock CPU scene)"

    def capabilities(self):
        return DatasetCapabilities(
            rgb=True, depth=False, instance_masks=True, points_3d=True, camera_params=True, live_render=True, optimization=False
        )

    def load_scene(self, scene_id: Any) -> SceneHandle:
        return _MockSceneHandle(int(scene_id), img_size=self.image_size)


def test_config_files_load_and_roundtrip(tmp_path: Path):
    for rel in ("configs/default.yaml", "configs/kaggle_quick.yaml", "configs/multi_dataset.yaml"):
        cfg = load_config(rel)
        assert cfg.datasets
        assert cfg.metrics.geometric
    saved = save_config(cfg, tmp_path / "resolved.yaml")
    reloaded = load_config(saved)
    assert reloaded.seed == cfg.seed
    assert reloaded.metrics.region == cfg.metrics.region


def test_registry_aliases_and_selection():
    cfg = EvalConfig()
    metrics = build_selected_metrics(cfg)
    names = {m.spec.name for m in metrics}
    assert {"Hard", "Soft", "SoftGrid", "MSE", "PSNR", "SSIM", "MS-SSIM", "IoU", "Dice", "Boundary F-score"} <= names
    assert METRIC_REGISTRY.resolve_name("SigLIP2") == "SigLIP 2"
    assert METRIC_REGISTRY.resolve_name("PE") == "Perception Encoder"
    assert METRIC_REGISTRY.resolve_name("Reproj-px") == "Reprojection Error"


def test_image_metrics_identities_and_monotonicity():
    rng = np.random.default_rng(7)
    base = rng.integers(0, 256, size=(2, 64, 64, 3), dtype=np.uint8)
    noisy = np.clip(base.astype(np.int32) + rng.integers(-35, 36, size=base.shape), 0, 255).astype(np.uint8)

    assert np.allclose(compute_mse(base, base), 0.0)
    assert np.allclose(compute_psnr(base, base), 100.0)
    assert np.allclose(compute_ssim(base, base), 1.0, atol=1e-6)
    assert np.allclose(compute_msssim(base, base), 1.0, atol=1e-6)

    assert (compute_mse(noisy, base) > 0.0).all()
    assert (compute_psnr(noisy, base) < 100.0).all()
    assert (compute_ssim(noisy, base) < 0.98).all()
    assert (compute_msssim(noisy, base) < 0.99).all()


def test_region_boundary_fscore_and_void_handling():
    tgt = np.zeros((32, 32), dtype=np.int32)
    tgt[8:24, 8:24] = 1
    cand_same = tgt.copy()
    cand_shift_1 = np.zeros_like(tgt)
    cand_shift_1[9:25, 9:25] = 1
    cand_shift_6 = np.zeros_like(tgt)
    cand_shift_6[14:30, 14:30] = 1

    assert instance_boundary_fscore(cand_same, tgt, tolerance_px=2.0) == pytest.approx(1.0)
    f_near = instance_boundary_fscore(cand_shift_1, tgt, tolerance_px=2.0)
    f_far = instance_boundary_fscore(cand_shift_6, tgt, tolerance_px=1.0)
    assert 0.7 < f_near <= 1.0
    assert f_far < f_near

    # All-void or all-background returns NaN instead of fabricating 0.
    bg = np.zeros((16, 16), dtype=np.int32)
    assert np.isnan(instance_boundary_fscore(bg, bg))


def test_controlled_perturbation_sweeps_and_pose_errors():
    gt = {
        "K": np.array([[[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]]], dtype=np.float32),
        "R": np.eye(3, dtype=np.float32)[None],
        "t": np.zeros((1, 3), dtype=np.float32),
    }
    t_sweep = apply_translation_sweep(gt, unit=2.0, steps_m=[0.25, 0.75], axis="right")
    err_t = compute_pose_errors_np(t_sweep, gt, unit=2.0)
    assert np.allclose(err_t["trans_m"], [0.25, 0.75], atol=1e-5)
    assert np.allclose(err_t["rot_deg"], 0.0, atol=1e-4)

    r_sweep = apply_rotation_sweep(gt, [10.0, 35.0], axis="yaw")
    err_r = compute_pose_errors_np(r_sweep, gt, unit=2.0)
    assert np.allclose(err_r["rot_deg"], [10.0, 35.0], atol=1e-3)
    assert np.allclose(err_r["trans_m"], 0.0, atol=1e-6)

    f_sweep = apply_focal_sweep(gt, [0.5, 2.0])
    err_f = compute_pose_errors_np(f_sweep, gt, unit=2.0)
    assert np.allclose(err_f["logf"], np.log(2.0), atol=1e-5)


def test_intergs_unavailable_and_prerendered(tmp_path: Path):
    adapter_missing = InterGSDatasetAdapter(DatasetOptions(root=None))
    ok, reason = adapter_missing.check_available()
    assert not ok and "not configured" in reason

    # Populate a tiny valid pre-rendered InteriorGS scene folder.
    sc_dir = tmp_path / "scene_a"
    sc_dir.mkdir()
    img_t = np.full((32, 32, 3), 120, dtype=np.uint8)
    img_c = np.full((32, 32, 3), 125, dtype=np.uint8)
    Image.fromarray(img_t).save(sc_dir / "t.png")
    Image.fromarray(img_c).save(sc_dir / "c.png")
    cam = {"K": [[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]], "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}
    manifest = {"unit": 1.0, "pairs": [{"target_cam": cam, "candidate_cam": cam, "target_rgb": "t.png", "candidate_rgb": "c.png", "scale": 0.1}]}
    (sc_dir / "pairs.json").write_text(json.dumps(manifest), encoding="utf-8")

    adapter_ok = InterGSDatasetAdapter(DatasetOptions(root=str(tmp_path), scenes=["scene_a"]), image_size=32)
    ok2, _ = adapter_ok.check_available()
    assert ok2
    sc_handle = adapter_ok.load_scene("scene_a")
    pairs = sc_handle.get_prerendered_pairs(np.random.default_rng(0))
    assert pairs is not None and pairs["target_rgb"].shape == (1, 32, 32, 3)


def test_graceful_unavailable_metrics_and_end_to_end_pipeline(tmp_path: Path):
    # Test pipeline end-to-end with mock live dataset + unconfigured intergs dataset.
    cfg = EvalConfig(
        seed=0,
        image_size=64,
        output_dir=str(tmp_path / "out"),
        datasets=["mock_synth", "intergs"],
        dataset_options={
            "mock_synth": DatasetOptions(scenes=[1, 2], n_pairs_per_scene=12),
            "intergs": DatasetOptions(root=None),
        },
    )
    cfg.metrics.geometric = ["Hard", "SE3-geo"]  # Will gracefully report unavailable on CPU without CUDA/PyTorch3D
    cfg.metrics.image = ["MSE", "PSNR", "SSIM", "MS-SSIM"]
    cfg.metrics.perceptual = ["Perception Encoder"]  # Will gracefully report unavailable if perception_models missing
    cfg.metrics.region = ["IoU", "Dice", "Boundary F-score"]
    cfg.evaluation.sensitivity.n_anchors_per_scene = 1
    cfg.evaluation.sensitivity.trans_steps_m = [0.1, 0.5]
    cfg.evaluation.sensitivity.rot_steps_deg = [5.0, 25.0]
    cfg.evaluation.sensitivity.focal_ratios = [0.75, 1.25]
    cfg.optimization.enabled = False
    cfg.visualization.num_samples = 3

    manifest = run_pipeline(
        cfg,
        dataset_adapters={"mock_synth": _MockAdapter(cfg.dataset_options["mock_synth"], image_size=64)},
    )
    assert manifest["datasets"]["mock_synth"]["status"] == "ok"
    assert manifest["datasets"]["intergs"]["status"] == "unavailable"

    ds_dir = tmp_path / "out" / "mock_synth"
    assert (ds_dir / "pairs_metrics.csv").is_file()
    assert (ds_dir / "summary_distributions.csv").is_file()
    assert (ds_dir / "correlation_matrix.csv").is_file()
    assert (ds_dir / "sensitivity_summary.csv").is_file()
    assert (ds_dir / "separability_summary.csv").is_file()
    assert (ds_dir / "report.md").is_file()
    assert (ds_dir / "report.html").is_file()
    assert list((ds_dir / "visual_cards").glob("pair_*.png"))
    assert (tmp_path / "out" / "cross_dataset_report.md").is_file()
    assert (tmp_path / "out" / "cross_dataset_report.html").is_file()

    # Cache should have hits on a second identical run.
    manifest2 = run_pipeline(
        cfg,
        dataset_adapters={"mock_synth": _MockAdapter(cfg.dataset_options["mock_synth"], image_size=64)},
    )
    assert manifest2["cache_stats"]["hits"] > 0

    # ROC-AUC and separability sanity check
    fpr, tpr, auc = compute_roc_curve(np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.2, 0.1]))
    assert auc == pytest.approx(1.0) and fpr[0] == 0.0 and tpr[-1] == 1.0
