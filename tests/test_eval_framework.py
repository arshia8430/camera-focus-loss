"""Comprehensive CPU unit and end-to-end tests for `eval_framework` and `experiments`."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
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
from eval_framework.evaluation.separability import compute_pr_auc
from eval_framework.pipeline import run_pipeline
from eval_framework.registry import METRIC_REGISTRY
from experiments.perturbations import (
    apply_focal_sweep,
    apply_rotation_sweep,
    apply_translation_sweep,
    compute_pose_errors_np,
    label_separability_pairs,
)


def test_dinov3_timm_preset_scores_cls_cosine(monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from eval_framework.metrics import perceptual

    class FakeBackbone(torch.nn.Module):
        def forward_features(self, images):
            cls = images[:, :2, 0, 0]
            patch = torch.ones_like(cls)
            return torch.stack([cls, patch], dim=1)

    model_ids = []

    def create_model(checkpoint, *, pretrained):
        assert pretrained
        model_ids.append(checkpoint)
        return FakeBackbone()

    data = SimpleNamespace(
        resolve_model_data_config=lambda model: {},
        create_transform=lambda **kwargs: lambda image: torch.tensor(np.asarray(image)).permute(2, 0, 1),
    )
    monkeypatch.setitem(sys.modules, "timm", SimpleNamespace(create_model=create_model, data=data))
    monkeypatch.setattr(perceptual, "_MODEL_CACHE", {})
    monkeypatch.setattr(perceptual, "_require_torch", lambda: (torch, torch.device("cpu")))
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/human_alignment_timm.yaml")
    metrics = build_selected_metrics(cfg)
    assert len(metrics) == 24
    evaluator = next(metric for metric in metrics if metric.spec.name == "DINOv3")
    target = np.array([[[[255, 0, 0]]], [[[0, 255, 0]]]], dtype=np.uint8)
    candidate = np.array([[[[0, 255, 0]]], [[[0, 128, 0]]]], dtype=np.uint8)
    result = evaluator.evaluate(MetricContext("study", "room", target_rgb=target, candidate_rgb=candidate))
    assert model_ids == [cfg.metrics.checkpoints.dinov3]
    assert result.status == "ok"
    np.testing.assert_allclose(result.values, [0.0, 1.0])


def test_human_score_extension_allows_new_dinov3_checkpoint(tmp_path):
    from scripts.run_human_alignment import load_extension_scores

    path = tmp_path / 'metric_scores.csv'
    official = EvalConfig()
    (tmp_path / 'score_manifest.json').write_text(json.dumps({
        'image_size': 224, 'metric_settings': official.to_dict()['metrics'],
    }))
    cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/human_alignment_timm.yaml')
    metrics = build_selected_metrics(cfg)
    scores = pd.DataFrame({'trial': [0, 1], 'MSE': [0.2, 0.1], 'study_fingerprint': 'study'})
    scores.to_csv(path, index=False)
    previous = load_extension_scores(path, 'study', [0, 1], cfg, metrics)
    assert previous.MSE.tolist() == [0.2, 0.1]

    scores['DINOv3'] = [0.6, 0.7]
    scores.to_csv(path, index=False)
    with pytest.raises(ValueError, match='checkpoint settings differ for DINOv3'):
        load_extension_scores(path, 'study', [0, 1], cfg, metrics)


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
    for rel in ("configs/default.yaml", "configs/kaggle_quick.yaml", "configs/multi_dataset.yaml", "configs/kaggle_all_metrics.yaml",
                "configs/kaggle_comprehensive.yaml", "configs/kaggle_hssd_followup.yaml",
                "configs/kaggle_dinov3_synth.yaml", "configs/interiorgs_exported.yaml"):
        cfg = load_config(rel)
        assert cfg.datasets
        assert cfg.metrics.geometric
    saved = save_config(cfg, tmp_path / "resolved.yaml")
    reloaded = load_config(saved)
    assert reloaded.seed == cfg.seed
    assert reloaded.metrics.region == cfg.metrics.region


def test_threshold_config_inheritance_and_resolved_roundtrip(tmp_path):
    from eval_framework.config import apply_threshold_config

    default = load_config("configs/kaggle_hssd_followup.yaml")
    assert default.optimization.pose_success.rotation_deg == 2.0
    assert default.optimization.pose_success.translation_fraction == 0.01
    assert default.optimization.pose_success.log_focal == 0.02
    assert default.evaluation.separability.positive_depth_alignment_min == 0.65
    assert default.evaluation.separability.negative_depth_alignment_max == 0.30
    assert default.evaluation.human_threshold_profile is None
    alt = tmp_path / "human_aligned.yaml"
    alt.write_text(f"extends: {Path(default.thresholds_source)}\npose_success:\n  rotation_deg: 4.0\n  translation_m: 0.08\nseparability:\n  positive_depth_alignment_min: 0.75\nhuman_threshold_profile: final.json\n")
    apply_threshold_config(default, alt)
    assert default.optimization.pose_success.rotation_deg == 4.0
    assert default.optimization.pose_success.translation_m == .08
    assert default.optimization.pose_success.log_focal == .02
    assert default.evaluation.separability.positive_depth_alignment_min == .75
    assert default.evaluation.separability.negative_depth_alignment_max == .30
    assert default.evaluation.human_threshold_profile == str(tmp_path / "final.json")
    resolved = save_config(default, tmp_path / "resolved.json")
    alt.unlink()
    assert load_config(resolved).to_dict() == default.to_dict()
    profile = tmp_path / "final.json"
    profile.write_text(json.dumps({"version": 1, "metrics": {"Hard": {"threshold": .003, "direction": "<="}}}))
    apply_threshold_config(default, profile)
    assert default.optimization.pose_success.rotation_deg == 4.0
    assert default.evaluation.human_threshold_profile == str(profile)


def test_registry_aliases_and_selection():
    cfg = EvalConfig()
    metrics = build_selected_metrics(cfg)
    names = {m.spec.name for m in metrics}
    assert {"Hard", "Soft", "SoftGrid", "MSE", "PSNR", "SSIM", "MS-SSIM", "IoU", "Dice", "Boundary F-score"} <= names
    assert METRIC_REGISTRY.resolve_name("SigLIP2") == "SigLIP 2"
    assert METRIC_REGISTRY.resolve_name("PE") == "Perception Encoder"
    assert METRIC_REGISTRY.resolve_name("Reproj-px") == "Reprojection Error"
    assert METRIC_REGISTRY.resolve_name("Mistral Multimodal Embed") == "Clipstral"
    assert "Clipstral" in names


def test_clipstral_image_features_and_cache(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from eval_framework.metrics import perceptual

    calls = []

    class Processor:
        def __call__(self, images):
            assert all(isinstance(image, Image.Image) for image in images)
            return {"pixel_values": [torch.tensor(np.array(image)) for image in images]}

    class Model:
        def eval(self):
            return self

        def to(self, device):
            assert device.type == "cpu"
            return self

        def get_image_features(self, pixels):
            assert isinstance(pixels, list)
            assert all(p.dtype == torch.float32 for p in pixels)
            calls.append(len(pixels))
            embeddings = torch.zeros(len(pixels), 1024)
            for i, pixel in enumerate(pixels):
                embeddings[i, int(pixel[0, 0].argmax())] = 1.0
            return embeddings

    def load_processor(checkpoint, **kwargs):
        assert checkpoint == "mistralai/Mistral-Multimodal-Embed-1B"
        assert kwargs == {"size": 224, "revision": "test-revision", "trust_remote_code": True}
        return Processor()

    def load_model(checkpoint, **kwargs):
        assert kwargs == {"dtype": torch.float32, "revision": "test-revision", "trust_remote_code": True}
        return Model()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoImageProcessor=SimpleNamespace(from_pretrained=load_processor),
        AutoModel=SimpleNamespace(from_pretrained=load_model),
    ))
    monkeypatch.setattr(perceptual, "_MODEL_CACHE", {})
    monkeypatch.setattr(perceptual, "_require_torch", lambda: (torch, torch.device("cpu")))
    cfg = EvalConfig()
    cfg.metrics.geometric = cfg.metrics.image = cfg.metrics.region = []
    cfg.metrics.perceptual = ["Clipstral"]
    cfg.metrics.checkpoints.clipstral_revision = "test-revision"
    metric, = build_selected_metrics(cfg)

    rgb = np.zeros((5, 28, 28, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    changed = rgb.copy()
    changed[1, ..., 0] = 0
    changed[1, ..., 1] = 255
    cache = CacheManager(tmp_path)
    context = MetricContext("synth", 1, target_rgb=rgb, candidate_rgb=changed, cache=cache)
    result = metric.evaluate(context)
    assert result.status == "ok"
    assert result.values.tolist() == pytest.approx([1, 0, 1, 1, 1])
    assert calls == [1, 1]
    assert metric.evaluate(context).values.tolist() == pytest.approx(result.values)
    assert calls == [1, 1]
    assert cache.stats["hits"] >= 3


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
    np.save(sc_dir / "d.npy", np.full((32, 32), 2.0, dtype=np.float32))
    pair = {"target_cam": cam, "candidate_cam": cam, "target_rgb": "t.png", "candidate_rgb": "c.png",
            "target_depth": "d.npy", "candidate_depth": "d.npy", "scale": 0.1}
    manifest = {"unit": 1.0, "pairs": [{**pair, "similar": 0}, {**pair, "similar": 1}]}
    (sc_dir / "pairs.json").write_text(json.dumps(manifest), encoding="utf-8")

    adapter_ok = InterGSDatasetAdapter(DatasetOptions(root=str(tmp_path), scenes=["scene_a"]), image_size=32)
    ok2, _ = adapter_ok.check_available()
    assert ok2
    sc_handle = adapter_ok.load_scene("scene_a")
    pairs = sc_handle.get_prerendered_pairs(np.random.default_rng(0))
    assert pairs is not None and pairs["target_rgb"].shape == (2, 32, 32, 3)
    assert pairs["target_cam"]["K"][0, 0, 0] == pytest.approx(224)
    assert sc_handle.capabilities.depth and np.all(pairs["target_depth"] == 2)
    options = DatasetOptions(root=str(tmp_path), scenes=["scene_a"], n_pairs_per_scene=1)
    cfg = EvalConfig(image_size=32, output_dir=str(tmp_path / "out"), datasets=["intergs"],
                     dataset_options={"intergs": options})
    cfg.metrics.geometric = cfg.metrics.perceptual = cfg.metrics.region = []
    cfg.metrics.image = ["MSE"]
    cfg.evaluation.correlations = cfg.evaluation.sensitivity.enabled = False
    cfg.optimization.enabled = cfg.visualization.enabled = False
    cfg.evaluation.separability.reference = "reference_labels"
    cfg.evaluation.separability.pairs_per_class_per_scene = 1
    result = run_pipeline(cfg)
    assert result["datasets"]["intergs"]["n_pairs"] == 1
    assert result["datasets"]["intergs"]["separability_status"] == "ok"
    sep = pd.read_csv(tmp_path / "out" / "intergs" / "separability_pairs.csv")
    assert set(sep.separability_label) == {0, 1}


def test_native_interiorgs_camera_transform_and_resolution(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from eval_framework.datasets.intergs_live import InteriorGSLiveScene

    k = [[224, 0, 112], [0, 224, 112], [0, 0, 1]]
    r = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    t = [2, 3, 4]
    (tmp_path / "cameras.json").write_text(json.dumps({"cameras": [{"K": k, "R": r, "t": t}]}))
    scene = InteriorGSLiveScene("test", tmp_path, 32)
    scene.sh_degree = 0
    scene._data = (torch.zeros(1, 3),) * 5

    def rasterize(*args, sh_degree, render_mode, **kwargs):
        view, intrinsics, width, height = args[5:]
        assert view[0, :3, :3].tolist() == np.transpose(r).tolist()
        assert view[0, :3, 3].tolist() == [-3, 2, -4]
        assert intrinsics[0, 0, 0] == width
        channels = 1 if render_mode == "ED" else 3
        return torch.ones(1, height, width, channels), torch.ones(1, height, width, 1), {}

    monkeypatch.setitem(sys.modules, "gsplat", SimpleNamespace(rasterization=rasterize))
    camera = scene.sample_gt(np.random.default_rng(42))
    assert scene.render_rgb(camera).shape == (1, 32, 32, 3)
    assert scene.render_depth(camera).shape == (1, 32, 32)
    assert scene.cam_valid(camera).tolist() == [True]


def test_pair_render_failure_preserves_other_scenes(tmp_path):
    from experiments.protocols import run_paired_protocol

    class BrokenScene(_MockSceneHandle):
        def render_rgb(self, cam):
            raise RuntimeError("simulated render failure")

        def release(self):
            self.released = True

    failed = BrokenScene(1)
    working = _MockSceneHandle(2)
    cfg = EvalConfig(image_size=64, dataset_options={"mock_synth": DatasetOptions(n_pairs_per_scene=6)})
    rows, _, bundles = run_paired_protocol([failed, working], [], cfg, "mock_synth", CacheManager(tmp_path))
    assert failed.released
    assert "simulated render failure" in bundles[1]["error"]
    assert set(rows.scene) == {2}
    assert len(rows) == 6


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
    profile_path = tmp_path / "human_profile.json"
    profile_path.write_text(json.dumps({"version": 1, "image_size": 64, "max_acceptable_rating": 2,
                                        "metrics": {"MSE": {"direction": "<=", "threshold": .01}}}))
    cfg.evaluation.human_threshold_profile = str(profile_path)
    cfg.metrics.geometric = ["Hard", "SE3-geo"]  # Will gracefully report unavailable on CPU without CUDA/PyTorch3D
    cfg.metrics.image = ["MSE", "PSNR", "SSIM", "MS-SSIM"]
    cfg.metrics.perceptual = ["Perception Encoder"]  # Will gracefully report unavailable if perception_models missing
    cfg.metrics.region = ["IoU", "Dice", "Boundary F-score"]
    cfg.evaluation.archive_scored_views = True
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
    for filename in ("pairs_metrics.csv", "sensitivity_raw.csv", "separability_pairs.csv"):
        scored = pd.read_csv(ds_dir / filename)
        assert scored.target_view_file.notna().all()
        assert scored.candidate_view_file.map(lambda p: (ds_dir / p).is_file()).all()
        if filename != "pairs_metrics.csv":
            assert {"target_K_0", "candidate_R_0", "scene_units_per_metre"} <= set(scored)
    human = pd.read_csv(ds_dir / "human_threshold_predictions.csv")
    assert set(human.stage) == {"pairs", "sensitivity", "separability"}
    assert set(human.metric) == {"MSE"}
    assert human.human_aligned_acceptable.eq(human.score <= .01).all()
    assert (tmp_path / "out" / "cross_dataset_human_alignment.csv").is_file()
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


def test_tied_separability_is_invariant_to_pair_order():
    labels = np.array([0, 1, 0, 1])
    scores = np.ones(4)
    for order in [np.arange(4), np.arange(4)[::-1]]:
        x, y, roc = compute_roc_curve(labels[order], scores[order])
        assert list(x) == list(y) == [0, 1]
        assert roc == pytest.approx(0.5)
        assert compute_pr_auc(labels[order], scores[order]) == pytest.approx(0.5)


def test_enabled_optimization_pipeline_uses_real_torch_optimizer(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from dataclasses import replace
    from types import SimpleNamespace
    from eval_framework.metrics import perceptual

    class MockLPIPS(torch.nn.Module):
        def __init__(self, net):
            super().__init__()

        def forward(self, candidate, target):
            return (candidate - target).square().mean((1, 2, 3), keepdim=True)

    monkeypatch.setitem(sys.modules, "lpips", SimpleNamespace(LPIPS=MockLPIPS))
    monkeypatch.setattr(perceptual, "_MODEL_CACHE", {})

    class DifferentiableMock(_MockSceneHandle):
        def render_rgb(self, cam):
            tensors = {key: torch.as_tensor(value, dtype=torch.float32) for key, value in cam.items()}
            rgb = self.render_optimization_rgb(tensors)
            return rgb.permute(0, 2, 3, 1).mul(255).round().byte().cpu().numpy()

        def render_optimization_rgb(self, cam):
            x = torch.linspace(-1, 1, self.img_size, device=cam["t"].device)
            yy, xx = torch.meshgrid(x, x, indexing="ij")
            t = cam["t"][:, :, None, None]
            angle = cam["R"][:, 0, 2, None, None]
            focal = cam["K"][:, 0, 0, None, None] / self.img_size
            return torch.stack([torch.sigmoid(4 * (xx - t[:, 0] + angle)),
                                torch.sigmoid(4 * (yy - t[:, 1])),
                                torch.sigmoid(focal * (xx + yy - t[:, 2]))], dim=1)

    class LiveAdapter(_MockAdapter):
        def capabilities(self):
            return replace(super().capabilities(), optimization=True, differentiable_rgb=True)

        def load_scene(self, scene_id):
            sc = DifferentiableMock(scene_id, self.image_size)
            sc.capabilities = self.capabilities()
            return sc

    options = DatasetOptions(scenes=[1, 2], n_pairs_per_scene=8, perturbation_scales=[0.1, 0.3])
    cfg = EvalConfig(image_size=32, output_dir=str(tmp_path), datasets=["mock_synth"],
                     dataset_options={"mock_synth": options})
    cfg.metrics.image = ["MSE", "PSNR", "SSIM", "MS-SSIM"]
    cfg.metrics.perceptual = ["LPIPS"]
    cfg.metrics.region = ["IoU"]
    cfg.evaluation.max_samples = 12
    cfg.evaluation.sensitivity.enabled = False
    objectives = [*cfg.metrics.geometric, *cfg.metrics.image, "MSE-Pyramid", "LPIPS"]
    cfg.optimization.metrics = [*objectives, "IoU"]
    cfg.optimization.allow_differentiable_image = True
    cfg.optimization.max_samples = 6
    cfg.optimization.samples_per_scene = 3
    cfg.optimization.batch_size = 2
    cfg.optimization.gradient_checks = True
    cfg.optimization.steps = 49
    cfg.optimization.snap_every = 20
    cfg.optimization.extra_snapshot_steps = [1, 5, 10, 100]
    cfg.optimization.pose_success.rotation_deg = 3.0
    cfg.optimization.pose_success.translation_m = .07
    cfg.optimization.pose_success.log_focal = .04
    cfg.evaluation.archive_scored_views = True
    cfg.visualization.num_samples = 1
    manifest = run_pipeline(cfg, dataset_adapters={"mock_synth": LiveAdapter(options, image_size=32)})
    dataset = manifest["datasets"]["mock_synth"]
    assert dataset["optimization_status"] == "partial"
    assert dataset["n_pairs"] == 12
    methods = {r["optimizer"]: r["status"] for r in dataset["optimizer_statuses"]}
    assert methods == {**dict.fromkeys(objectives, "ok"), "IoU": "unsupported_optimizer"}
    root = tmp_path / "mock_synth"
    pairs = pd.read_csv(root / "pairs_metrics.csv")
    assert set(pairs["perturbation_scale"].round(3)) == {0.1, 0.3}
    assert pairs.groupby("scene").size().tolist() == [6, 6]
    trace = pd.read_csv(root / "optimization_trajectory.csv")
    final = pd.read_csv(root / "optimization_final.csv")
    assert final.rotation_threshold_deg.eq(3.0).all()
    assert np.allclose(final.translation_threshold_m, .07)
    assert final.log_focal_threshold.eq(.04).all()
    expected_success = (final.rot_deg < 3.0) & (final.trans_m < .07) & (final.logf < .04)
    assert final.pose_success.eq(expected_success).all()
    assert trace[trace["optimizer"] == "Hard"]["step"].unique().tolist() == [0, 1, 5, 10, 20, 40, 49]
    assert dataset["optimization_snapshot_steps"] == [0, 1, 5, 10, 20, 40, 49]
    assert (root / "optimization_checkpoint_summary.csv").is_file()
    archived_path = root / trace["target_view_file"].iloc[0]
    with np.load(archived_path, allow_pickle=False) as archived:
        assert archived["rgb"].shape == (32, 32, 3)
        assert archived["masks"].shape == (32, 32)
    assert trace[trace.view_valid].candidate_view_file.map(lambda p: (root / p).is_file()).all()
    np.testing.assert_allclose(trace.LPIPS, 4 * trace.MSE, equal_nan=True, atol=1e-6)
    assert final.LPIPS.notna().all()
    assert final.groupby("optimizer")["sample_uid"].apply(frozenset).nunique() == 1
    assert np.isfinite(final.objective_loss).all()
    assert final.batch_size.max() <= 2
    assert final.groupby(["scene", "optimizer"]).size().eq(3).all()
    for label in ("Hard", "Soft", "SoftGrid", "P-MSE", "MSE", "MSE-Pyramid"):
        start = trace[(trace.optimizer == label) & (trace.step == 0)].objective_loss.mean()
        end = final[final.optimizer == label].objective_loss.mean()
        assert np.isfinite(end) and end < start
    objectives = pd.read_csv(root / "optimization_objective_trace.csv")
    assert objectives.groupby(["optimizer", "sample_uid"]).size().eq(50).all()
    camera_columns = [c for c in trace if c.startswith("camera_")]
    keys = ["scene", "sample_uid", "optimizer", "step"]
    matched = trace[trace.optimizer != "initial"].merge(objectives[keys + camera_columns], on=keys, suffixes=("_checkpoint", "_step"))
    for column in camera_columns:
        np.testing.assert_allclose(matched[f"{column}_checkpoint"], matched[f"{column}_step"], atol=1e-7)
    for _, sample in objectives[objectives.optimizer == "MSE"].groupby("sample_uid"):
        assert (sample.acceptance_loss.diff().dropna() <= 1e-8).all()
    assert list((root / "visual_cards").glob("opt_*.png"))
    assert list((root / "visual_cards").glob("opt_*.gif"))
    assert (root / "plots" / "optimization_curves.png").is_file()
    assert (root / "plots" / "optimization_objectives.png").is_file()
    assert (root / "plots" / "optimization_pose_convergence.png").is_file()
    assert (tmp_path / "cross_dataset_optimization.csv").is_file()
    assert set(final.difficulty) == {"near", "medium", "far"}
    assert final.groupby("optimizer").size().eq(6).all()
    diagnostics = pd.read_csv(root / "optimization_gradient_checks.csv")
    assert len(diagnostics) == 14 and diagnostics.status.eq("ok").all()
    assert diagnostics.direction_agrees.any()
    thresholds = pd.read_csv(root / "optimization_thresholds.csv")
    assert set(thresholds.threshold_multiplier) == {0.5, 1.0, 2.0}
    assert (root / "optimization_by_difficulty.csv").is_file()
    assert (root / "optimization_paired_comparisons.csv").is_file()
    assert (root / "metric_stage_coverage.csv").is_file()
    from scripts.replay_rgb_metrics import replay_run
    destination = tmp_path / "replay"
    assert replay_run(tmp_path, destination, ["MSE"])
    replayed = pd.read_csv(destination / "mock_synth" / "optimization_trajectory.csv")
    np.testing.assert_allclose(replayed.MSE, trace.MSE, equal_nan=True, atol=1e-8)
    assert (destination / "mock_synth" / "optimization_checkpoint_summary.csv").is_file()


def test_differentiable_structural_scores_match_eval_metrics():
    torch = pytest.importorskip("torch")
    from eval_framework.metrics.image import MSSSIMMetric, SSIMMetric

    a = torch.rand(2, 3, 32, 33, generator=torch.Generator().manual_seed(7), requires_grad=True)
    b = 0.7 * a.detach() + 0.3 * torch.flip(a.detach(), dims=(-1,))
    a_np, b_np = [x.detach().permute(0, 2, 3, 1).numpy() for x in (a, b)]
    for metric, reference in [(SSIMMetric(), compute_ssim), (MSSSIMMetric(), compute_msssim)]:
        loss = metric.rgb_objective(a.device)(a, b)
        assert np.allclose((1 - loss).detach().numpy(), reference(a_np, b_np), atol=3e-6)
        (grad,) = torch.autograd.grad(loss.sum(), a)
        assert torch.isfinite(grad).all() and grad.abs().max() > 0


def test_depth_view_reference_identity_and_displacement():
    from eval_framework.evaluation.view_reference import depth_view_reference

    camera = _MockSceneHandle(1, 224).sample_gt(np.random.default_rng(1))
    depth = np.full((1, 64, 64), 2.0)
    identical = depth_view_reference(camera, camera, depth, depth)
    assert identical["surface_overlap"][0] == pytest.approx(1.0)
    assert identical["depth_alignment"][0] == pytest.approx(1.0)
    assert identical["depth_correspondence_error"][0] == pytest.approx(0.0, abs=1e-6)
    shifted = apply_translation_sweep(camera, 1.0, [0.5], "right")
    result = depth_view_reference(shifted, camera, depth, depth)
    assert 0.65 < result["surface_overlap"][0] < 0.85
    assert result["depth_alignment"][0] == 0.0
    assert result["depth_correspondence_error"][0] > 0.0
    assert result["depth_alignment_2pct"][0] <= result["depth_alignment"][0] <= result["depth_alignment_10pct"][0]
    mismatch = depth_view_reference(camera, camera, depth, depth + 1.0)
    assert mismatch["surface_overlap"][0] == 0.0


def test_dedicated_separability_balances_each_scene(tmp_path):
    options = DatasetOptions(scenes=[1, 2], n_pairs_per_scene=8, perturbation_scales=[1.0])
    cfg = EvalConfig(image_size=64, output_dir=str(tmp_path), datasets=["mock_synth"],
                     dataset_options={"mock_synth": options})
    cfg.metrics.geometric = cfg.metrics.perceptual = []
    cfg.metrics.image = ["MSE"]
    cfg.metrics.region = ["IoU"]
    cfg.evaluation.separability.reference = "pose"
    cfg.evaluation.separability.pairs_per_class_per_scene = 3
    cfg.evaluation.sensitivity.enabled = cfg.optimization.enabled = cfg.visualization.enabled = False
    manifest = run_pipeline(cfg, dataset_adapters={"mock_synth": _MockAdapter(options, image_size=64)})
    root = tmp_path / "mock_synth"
    pairs = pd.read_csv(root / "pairs_metrics.csv")
    separated = pd.read_csv(root / "separability_pairs.csv")
    assert len(pairs) == 16
    assert separated.groupby(["scene", "separability_label"]).size().tolist() == [3, 3, 3, 3]
    assert pd.read_csv(root / "separability_summary.csv").roc_auc.notna().all()
    assert manifest["datasets"]["mock_synth"]["separability_status"] == "ok"


def test_guard_rejects_misleading_gradient():
    torch = pytest.importorskip("torch")
    from optim import optimize

    camera = _MockSceneHandle(1, 224).sample_gt(np.random.default_rng(1))
    camera = {key: torch.as_tensor(value) for key, value in camera.items()}
    target = {key: value.clone() for key, value in camera.items()}
    target["t"][:, 0] = 1.0
    snaps, trace = [], []
    data = {"cams": camera, "gt": target, "thr_t": torch.tensor([0.1]), "ctx": {}}

    def surrogate(cam, target, ctx):
        return (cam["t"][:, 0] + 1.0).square()

    def hard_objective(cam):
        return (cam["t"][:, 0] - 1.0).square()

    optimize(surrogate, data, lr=0.1, steps=4, snaps=snaps, snap_every=1,
             acceptance_fn=hard_objective, acceptance_trace=trace)
    assert torch.equal(torch.stack(trace), torch.ones(5, 1))
    assert torch.equal(snaps[-1]["t"], camera["t"])


def test_learning_rate_tuning_uses_disjoint_held_out_scenes(tmp_path, monkeypatch):
    from eval_framework.optimization import tuning

    class TunableAdapter(_MockAdapter):
        def load_scene(self, scene_id):
            from dataclasses import replace
            sc = super().load_scene(scene_id)
            sc.capabilities = replace(sc.capabilities, optimization=True)
            return sc

    options = DatasetOptions(scenes=[1], tuning_scenes=[2], n_pairs_per_scene=6)
    cfg = EvalConfig(datasets=["mock_synth"], dataset_options={"mock_synth": options})
    cfg.optimization.tune_learning_rates = True
    cfg.optimization.metrics = ["Hard"]
    cfg.optimization.tuning_rates = [0.01, 0.02]
    seen = []

    def benchmark(bundles, metrics, config, dataset, cache, rates):
        seen.extend(bundles)
        lr = rates["Hard"]
        return {"status": "ok", "final": pd.DataFrame({"scene": [2], "pose_success": [lr == 0.02],
                                                        "normalized_pose_error": [1.0], "speed": [0.5]})}

    monkeypatch.setattr(tuning, "run_optimization_benchmark", benchmark)
    selected, table, status, _ = tuning.tune_learning_rates(TunableAdapter(options, 64), cfg, "mock_synth", [1], None)
    assert seen == [2, 2]
    assert selected == {"Hard": 0.02} and status == "ok"
    assert table.selected.sum() == 1
    cfg.optimization.tuning_loss_variants = {"Hard": ["Hard(zf=0.5)", "Hard(zf=1)"]}

    def variants(bundles, metrics, config, dataset, cache, rates):
        name, lr = next(iter(rates.items()))
        return {"status": "ok", "final": pd.DataFrame({"scene": [2],
                "pose_success": [name == "Hard(zf=0.5)" and lr == 0.02],
                "normalized_pose_error": [1.0], "speed": [0.5]})}

    monkeypatch.setattr(tuning, "run_optimization_benchmark", variants)
    selected, table, status, detail = tuning.tune_learning_rates(TunableAdapter(options, 64), cfg, "mock_synth", [1], None)
    assert selected == {"Hard": 0.02} and status == "ok"
    assert detail["selected_loss_keys"] == {"Hard": "Hard(zf=0.5)"}
    assert len(table) == 4 and table.selected.sum() == 1
    with pytest.raises(ValueError, match="overlap"):
        tuning.tune_learning_rates(TunableAdapter(options, 64), cfg, "mock_synth", [2], None)


def test_metric_geometry_is_invariant_to_scene_units_and_origin():
    torch = pytest.importorskip("torch")
    from eval_framework.metrics.geometric import camera_loss_in_metres
    from losses import LOSSES

    sample = _MockSceneHandle(1, 224).sample_gt(np.random.default_rng(1))
    target = {key: torch.as_tensor(value) for key, value in sample.items()}
    candidate = {key: value.clone() for key, value in target.items()}
    candidate["t"][:, 0] = 0.4
    candidate["K"][:, 1, 1] *= 1.2
    points = torch.tensor([[0.0, 0., 2.], [1., 1., 3.]])
    offset = torch.tensor([20., -10., 4.])
    shifted = lambda cam: {**cam, "t": cam["t"] * 3 + offset}
    for key in ("Hard(zf=1)", "SE3-geo", "Ray-Plucker", "DenseRay", "Reproj-px"):
        fn = LOSSES[key][0]
        baseline = camera_loss_in_metres(fn, candidate, target, {"pts": points}, 1)
        changed = camera_loss_in_metres(fn, shifted(candidate), shifted(target), {"pts": points * 3 + offset}, 3)
        assert torch.allclose(baseline, changed, atol=1e-5, rtol=1e-4)
    pose = compute_pose_errors_np(candidate, target)
    assert pose["logf"][0] == pytest.approx(np.log(1.2), abs=1e-6)


def test_tied_rank_agreement_is_order_invariant():
    from eval_framework.evaluation.correlation import rank_agreement

    scores = np.array([4.0, 3.0, 3.0, 1.0])
    reference = np.array([4.0, 2.0, 3.0, 1.0])
    first = rank_agreement(scores, reference, 2)
    order = np.array([3, 2, 1, 0])
    assert rank_agreement(scores[order], reference[order], 2) == pytest.approx(first)
    assert first[-1] == pytest.approx(0.75)


def test_boundary_stratification_selects_both_class_extremes():
    from experiments.protocols import _balanced_reference_selection

    labels = np.repeat([0, 1], 5)
    rules = np.repeat("depth_alignment", len(labels))
    margins = np.tile([0.01, 0.1, 0.2, 0.3, 0.8], 2)
    chosen = _balanced_reference_selection(labels, rules, margins, 2, np.random.default_rng(42))
    assert np.flatnonzero(chosen).tolist() == [0, 4, 5, 9]


def test_dataset_specific_capabilities_and_stage_coverage(tmp_path):
    options = DatasetOptions(scenes=[1, 2], n_pairs_per_scene=8, exclude_metrics=["IoU"],
                             optimization_enabled=False, sensitivity_enabled=False, max_scenes=1)
    cfg = EvalConfig(image_size=32, output_dir=str(tmp_path), datasets=["mock_synth"],
                     dataset_options={"mock_synth": options})
    cfg.metrics.geometric = cfg.metrics.perceptual = []
    cfg.metrics.image = ["MSE"]
    cfg.metrics.region = ["IoU"]
    cfg.visualization.enabled = False
    result = run_pipeline(cfg, dataset_adapters={"mock_synth": _MockAdapter(options, 32)})["datasets"]["mock_synth"]
    assert result["n_scenes"] == 1
    assert set(result["metric_statuses"]) == {"MSE"}
    assert result["optimization_status"] == result["sensitivity_status"] == "disabled"
    assert result["metric_stage_coverage"]["pairs"] == "ok"


def test_pyramid_objective_has_finite_gradients():
    torch = pytest.importorskip("torch")
    from eval_framework.metrics.image import mse_pyramid_objective

    target = torch.zeros(2, 3, 16, 16)
    candidate = torch.ones_like(target, requires_grad=True)
    loss = mse_pyramid_objective(candidate, target)
    assert torch.allclose(loss, torch.ones(2))
    gradient, = torch.autograd.grad(loss.sum(), candidate)
    assert torch.isfinite(gradient).all() and (gradient > 0).all()
    assert torch.equal(mse_pyramid_objective(target, target), torch.zeros(2))


def test_strict_cli_rejects_missing_stage_scores(monkeypatch, tmp_path):
    import run_benchmark

    monkeypatch.setattr(sys, "argv", ["run_benchmark.py", "--config", "configs/kaggle_quick.yaml",
                                      "--out", str(tmp_path), "--strict"])
    monkeypatch.setattr(run_benchmark, "run_pipeline", lambda cfg: {"datasets": {"synth": {
        "status": "ok", "optimization_status": "ok", "metric_statuses": {},
        "metric_stage_coverage": {"pairs": "ok", "optimization": "partial"},
    }}})
    with pytest.raises(SystemExit) as exc:
        run_benchmark.main()
    assert exc.value.code == 1
    assert json.loads((tmp_path / "manifest.json").read_text())["validation_complete"] is False


def test_guard_backtracking_only_rescores_unaccepted_cameras():
    torch = pytest.importorskip("torch")
    from optim import optimize

    camera = _MockSceneHandle(1, 224).sample_gt(np.random.default_rng(1))
    camera = {key: torch.as_tensor(np.repeat(value, 2, axis=0)) for key, value in camera.items()}
    target = {key: value.clone() for key, value in camera.items()}
    target["t"][:, 0] = 1.0
    data = {"cams": camera, "gt": target, "thr_t": torch.full((2,), 0.1), "ctx": {}}
    calls = []
    traces = []

    def objective(cam, target, ctx):
        return (cam["t"][:, 0] - torch.tensor([1.0, -1.0])).square()

    def guard(cam):
        return (cam["t"][:, 0] - 1.0).square()

    def subset(cam, indices):
        calls.append(indices.tolist())
        return guard(cam)

    optimize(objective, data, lr=0.1, steps=1, acceptance_fn=guard,
             acceptance_subset_fn=subset, acceptance_trace=traces, backtracks=3)
    assert calls == [[0, 1], [1], [1]]
    assert traces[-1][0] < traces[0][0]
    assert traces[-1][1] == traces[0][1]


def test_hssd_scene_is_cached_on_host_and_raster_capacity_is_safe(monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from eval_framework.datasets.hssd import HSSDSceneHandle
    from eval_framework.datasets.base import DatasetCapabilities
    from eval_framework.datasets.mesh_views import overflow_safe_bin_capacity

    calls = []

    class Mesh:
        def to(self, device):
            return self

    def make_scene(seed, assemble_on_cpu=False):
        assert assemble_on_cpu
        calls.append(seed)
        return {"mesh": Mesh(), "pts": torch.zeros(4, 3), "unit": 2.0,
                "face_instances": torch.zeros(5, dtype=torch.int32), "hssd_id": "test-room"}

    make_scene.cache_clear = lambda: None
    configure = lambda mesh: {"bin_size": 64, "max_faces_per_bin": overflow_safe_bin_capacity(3_735_188)}
    monkeypatch.setitem(sys.modules, "scene", SimpleNamespace(make_scene=make_scene, set_hssd_root=lambda root: None,
                                                             configure_framework_rasterizer=configure))
    handle = HSSDSceneHandle(12, DatasetCapabilities())
    assert handle.sc["unit"] == 2.0
    assert handle.render_metadata()["rasterizer"]["max_faces_per_bin"] == 7_470_376
    handle.release()
    assert handle._gpu_scene is None
    assert handle.sc["hssd_id"] == "test-room"
    assert calls == [12]
    handle.release()


def test_gpu_backbone_residency_is_exclusive(monkeypatch):
    from types import SimpleNamespace
    from eval_framework.metrics import perceptual

    class Model:
        def __init__(self):
            self.device = "cpu"

        def to(self, device):
            self.device = device if isinstance(device, str) else device.type
            return self

    monkeypatch.setattr(perceptual, "_ACTIVE_GPU_MODEL", None)
    first, second = Model(), Model()
    cuda = SimpleNamespace(type="cuda")
    perceptual._activate_model(first, cuda)
    assert first.device == "cuda"
    perceptual._activate_model(second, cuda)
    assert first.device == "cpu" and second.device == "cuda"
    perceptual.release_perceptual_gpu()
    assert second.device == "cpu"


def test_optimization_resume_reuses_completed_batch(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from dataclasses import replace
    import optim

    class LiveAdapter(_MockAdapter):
        def load_scene(self, scene_id):
            scene = super().load_scene(scene_id)
            scene.capabilities = replace(scene.capabilities, optimization=True)
            return scene

    options = DatasetOptions(scenes=[1], n_pairs_per_scene=6)
    cfg = EvalConfig(image_size=32, output_dir=str(tmp_path), datasets=["mock_synth"],
                     dataset_options={"mock_synth": options})
    cfg.metrics.geometric = ["Hard", "Soft"]
    cfg.metrics.image = ["MSE"]
    cfg.metrics.perceptual = []
    cfg.metrics.region = []
    cfg.evaluation.sensitivity.enabled = False
    cfg.evaluation.separability.enabled = False
    cfg.evaluation.archive_scored_views = True
    cfg.optimization.metrics = ["Hard", "Soft"]
    cfg.optimization.max_samples = 2
    cfg.optimization.steps = 3
    cfg.optimization.snap_every = 1
    cfg.visualization.enabled = False
    adapter = {"mock_synth": LiveAdapter(options, 32)}
    original = optim.optimize
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(optim, "optimize", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_pipeline(cfg, dataset_adapters=adapter, resume=True)
    partial = pd.read_csv(tmp_path / "mock_synth" / "optimization_final.partial.csv")
    assert set(partial.optimizer) == {"Hard"}
    calls.clear()

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(optim, "optimize", counted)
    run_pipeline(cfg, dataset_adapters=adapter, resume=True)
    assert len(calls) == 1
    final = pd.read_csv(tmp_path / "mock_synth" / "optimization_final.csv")
    assert final.groupby("optimizer").size().to_dict() == {"Hard": 2, "Soft": 2}
    assert not final.duplicated(["sample_uid", "optimizer"]).any()
    pd.testing.assert_frame_equal(final[final.optimizer == "Hard"].reset_index(drop=True), partial)
    calls.clear()
    run_pipeline(cfg, dataset_adapters=adapter, resume=True)
    assert calls == []
    report = tmp_path / "mock_synth" / "report.md"
    report.unlink()
    run_pipeline(cfg, dataset_adapters=adapter, resume=True)
    assert report.is_file() and calls == []
    cfg.optimization.steps += 1
    with pytest.raises(ValueError, match="configuration differs"):
        run_pipeline(cfg, dataset_adapters=adapter, resume=True)


def test_kaggle_worker_saves_progress_before_exit(tmp_path):
    import subprocess
    import time
    from zipfile import ZipFile

    run = tmp_path / "run"
    code = ('from pathlib import Path; import time; '
            f'root=Path({str(run)!r}); '
            '(root / "pairs_metrics.csv").write_text("score\\n1\\n"); '
            'time.sleep(3); '
            '(root / "manifest.json").write_text(\'{"validation_complete": true}\')')
    command = [sys.executable, "-m", "scripts.kaggle_worker", "--out", str(run), "--interval", "1",
               "--", sys.executable, "-c", code]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    partial = tmp_path / "run-latest-numerical.zip"
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if partial.is_file():
                with ZipFile(partial) as archive:
                    if "pairs_metrics.csv" in archive.namelist():
                        assert process.poll() is None
                        break
            time.sleep(.1)
        else:
            pytest.fail("No numerical snapshot while worker was running")
        output, _ = process.communicate(timeout=10)
        assert process.returncode == 0, output.decode()
        assert json.loads((run / "execution_status.json").read_text())["status"] == "complete"
        with ZipFile(tmp_path / "run.zip") as archive:
            assert {"pairs_metrics.csv", "manifest.json", "execution_status.json"} <= set(archive.namelist())
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


def test_tuning_resume_reuses_completed_rate(tmp_path, monkeypatch):
    from dataclasses import replace
    from eval_framework.checkpoint import Checkpoints
    from eval_framework.optimization import tuning

    class TunableAdapter(_MockAdapter):
        def load_scene(self, scene_id):
            scene = super().load_scene(scene_id)
            scene.capabilities = replace(scene.capabilities, optimization=True)
            return scene

    options = DatasetOptions(scenes=[1], tuning_scenes=[2], n_pairs_per_scene=6)
    cfg = EvalConfig(output_dir=str(tmp_path), datasets=["mock_synth"], dataset_options={"mock_synth": options})
    cfg.optimization.tune_learning_rates = True
    cfg.optimization.metrics = ["Hard"]
    cfg.optimization.tuning_rates = [0.01, 0.02]
    checkpoints = Checkpoints.for_run(cfg).child("tuning")
    seen = []

    def benchmark(bundles, metrics, config, dataset, cache, rates, **kwargs):
        lr = rates["Hard"]
        seen.append(lr)
        if lr == 0.02 and len(seen) == 2:
            raise KeyboardInterrupt
        return {"status": "ok", "final": pd.DataFrame({"scene": [2], "pose_success": [lr == 0.02],
                                                        "normalized_pose_error": [1.0], "speed": [0.5]})}

    monkeypatch.setattr(tuning, "run_optimization_benchmark", benchmark)
    adapter = TunableAdapter(options, 64)
    with pytest.raises(KeyboardInterrupt):
        tuning.tune_learning_rates(adapter, cfg, "mock_synth", [1], None, checkpoints=checkpoints)
    partial = pd.read_csv(tmp_path / "mock_synth" / "optimization_tuning.partial.csv")
    assert partial.learning_rate.tolist() == [0.01]
    selected, table, status, _ = tuning.tune_learning_rates(adapter, cfg, "mock_synth", [1], None, checkpoints=checkpoints)
    assert seen == [0.01, 0.02, 0.02]
    assert selected == {"Hard": 0.02} and status == "ok"
    assert len(table) == 2
