"""Learning-rate selection using camera pairs from disjoint tuning scenes."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from pathlib import Path

import numpy as np
import pandas as pd

from eval_framework.cache import fingerprint_payload
from eval_framework.checkpoint import write_partial_csv
from eval_framework.optimization.runner import run_optimization_benchmark
from eval_framework.registry import METRIC_REGISTRY
from experiments.perturbations import build_pair_suite, compute_pose_errors_np


def tune_learning_rates(adapter, cfg, dataset_name, evaluation_scene_ids, cache, checkpoints=None):
    settings = cfg.optimization
    if not settings.enabled or not settings.tune_learning_rates:
        return {}, pd.DataFrame(), "disabled", {}
    opts = cfg.dataset_options[dataset_name]
    ids = list(opts.tuning_scenes)
    if set(map(str, ids)) & set(map(str, evaluation_scene_ids)):
        raise ValueError(f"{dataset_name}: tuning scenes overlap evaluation scenes")
    if not ids:
        return {}, pd.DataFrame(), "unavailable", {"reason": "No disjoint tuning scenes configured"}
    bundles, errors = {}, {}
    for sid in ids:
        handle = None
        try:
            handle = adapter.load_scene(sid)
            if not handle.capabilities.optimization:
                errors[str(sid)] = "Scene has no live optimization backend"
                continue
            seed = cfg.seed + int(fingerprint_payload({"dataset": dataset_name, "scene": str(sid), "protocol": "tune"}), 16)
            suite = build_pair_suite(handle, np.random.default_rng(seed),
                                     min(opts.n_pairs_per_scene, max(12, 3 * settings.tuning_max_samples)),
                                     opts.perturbation_scales, opts.n_anchors_per_scene)
            pose = compute_pose_errors_np(suite["candidate_cam"], suite["target_cam"], unit=handle.unit)
            frame = pd.DataFrame(pose)
            frame["sample_uid"] = [f"{dataset_name}_tune_{sid}_{i:03d}" for i in range(len(frame))]
            frame["anchor"] = suite.get("anchors", np.zeros(len(frame), dtype=int))
            frame["perturbation_scale"] = suite["scales"]
            bundles[sid] = {"handle": handle, "suite": suite, "df": frame}
        except (ValueError, OSError, RuntimeError) as exc:
            errors[str(sid)] = str(exc)
        finally:
            if handle is not None:
                handle.release()
    if not bundles:
        return {}, pd.DataFrame(), "unavailable", {"scene_errors": errors}

    trials = []
    for name in dict.fromkeys(settings.metrics):
        metric_type = METRIC_REGISTRY.get(name) if METRIC_REGISTRY.has(name) else None
        spec = getattr(metric_type, "spec", None)
        image_objective = name == "MSE-Pyramid" or (spec is not None and spec.required_inputs == ("rgb",))
        grid = settings.image_tuning_rates if image_objective else settings.tuning_rates
        for variant in settings.tuning_loss_variants.get(name, [name]):
            tune_cfg = replace(cfg, optimization=replace(
                settings, metrics=[variant], max_samples=settings.tuning_max_samples,
                steps=settings.tuning_steps, snap_every=settings.tuning_steps, extra_snapshot_steps=[],
                tune_learning_rates=False, gradient_checks=False,
            ), visualization=replace(cfg.visualization, enabled=False),
                evaluation=replace(cfg.evaluation, archive_scored_views=False))
            for lr in sorted(set(grid)):
                trial_key = [name, variant, lr]
                saved = checkpoints.load(trial_key) if checkpoints else None
                if saved is not None:
                    trials.append(saved)
                    print(f"[{dataset_name}] resumed tuning {variant} lr={lr}", flush=True)
                    continue
                print(f"[{dataset_name}] tuning {variant} lr={lr}", flush=True)
                started = perf_counter()
                try:
                    kwargs = {"checkpoints": checkpoints.child(fingerprint_payload({"trial": trial_key}))} if checkpoints else {}
                    result = run_optimization_benchmark(bundles, [], tune_cfg, dataset_name, cache, {variant: lr}, **kwargs)
                except (RuntimeError, ValueError, OSError) as exc:
                    errors[f"{name}:{variant}:{lr}"] = f"{type(exc).__name__}: {exc}"
                    for bundle in bundles.values():
                        bundle["handle"].release()
                    continue
                elapsed = perf_counter() - started
                final = result.get("final", pd.DataFrame())
                if final.empty:
                    errors[f"{name}:{variant}:{lr}"] = result.get("reason", "No usable tuning trials")
                    continue
                trial = {
                    "optimizer": name, "loss_key": variant, "learning_rate": lr,
                    "pose_success": float(final.pose_success.mean()),
                    "median_log_error": float(np.log10(final.normalized_pose_error.clip(lower=1e-8)).median()),
                    "stable_speed": float(final.speed.mean()),
                    "n_samples": len(final), "n_scenes": int(final.scene.nunique()),
                    "steps": settings.tuning_steps, "status": result["status"], "elapsed_s": elapsed,
                }
                trials.append(trial)
                if checkpoints:
                    checkpoints.save(trial_key, trial)
                    write_partial_csv(Path(cfg.output_dir) / dataset_name / "optimization_tuning.partial.csv", [pd.DataFrame(trials)])
    table = pd.DataFrame(trials)
    chosen = {}
    chosen_losses = {}
    if not table.empty:
        table = table.sort_values(["pose_success", "median_log_error", "stable_speed", "learning_rate"],
                                  ascending=[False, True, False, True])
        eligible = table[table.status == "ok"]
        eligible = eligible[eligible.n_scenes == eligible.groupby("optimizer").n_scenes.transform("max")]
        eligible = eligible[eligible.n_samples == eligible.groupby("optimizer").n_samples.transform("max")]
        winners = eligible.drop_duplicates("optimizer").set_index("optimizer")
        chosen = winners["learning_rate"].to_dict()
        chosen_losses = winners["loss_key"].to_dict()
        table["selected"] = [chosen.get(name) == lr and chosen_losses.get(name) == variant
                             for name, lr, variant in zip(table.optimizer, table.learning_rate, table.loss_key)]
    status = "ok" if set(chosen) == set(settings.metrics) and not errors else ("partial" if chosen else "unavailable")
    return chosen, table, status, {"scene_ids": list(bundles), "errors": errors, "selected_loss_keys": chosen_losses}
