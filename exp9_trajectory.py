"""Match a moving reference camera and evaluate corresponding frames.

The procedural room provides RGB renders and ground-truth instance IDs.
Frames share a coherent initial camera path and are optimized independently
against the corresponding reference frames. Optimization uses the chosen
camera loss. Instance overlap and PE cosine similarity score the renders.

The default learning rate is shared across methods for a reproducible
comparison of this setup. Tune each method on separate scenes before
using this experiment to rank the methods by convergence.
"""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd

from instance_metrics import instance_overlap
from trajectory_preview import save_preview

DEFAULT_LOSSES = ("P-MSE", "SE3-geo", "Hard(zf=1)", "Soft(zf=1,s=4)", "SoftGrid(zf=1,s=4,r=48)")


def make_trajectory(sc, rng, frames):
    import torch

    from synth_scene import cam_valid, render_instances, sample_gt
    from utils import look_at_R, make_K

    anchor = sample_gt(rng, sc)
    eye = anchor["t"][0]
    forward = anchor["R"][0, :, 2]
    right = anchor["R"][0, :, 0].clone()
    right[1] = 0
    right = right / right.norm()
    focal = anchor["K"][0, 0, 0]
    t = torch.linspace(-1, 1, frames, device=eye.device)
    zeros = torch.zeros_like(t)
    aim_distance = max(float(np.linalg.norm(sc["focus"] - eye.cpu().numpy())), sc["unit"])
    aim = eye + aim_distance * forward

    # Try smaller sweeps if a larger one crosses furniture or the room shell.
    for width in (0.65, 0.40, 0.25, 0.15):
        eyes = eye + (width * sc["unit"] * t)[:, None] * right
        reference = dict(t=eyes, R=look_at_R(eyes, aim[None], zeros), K=make_K(focal.expand(frames)))
        start_eye = eyes - (0.35 * width * sc["unit"]) * forward
        start = dict(t=start_eye, R=look_at_R(start_eye, aim[None] + 0.15 * aim_distance * right,
                                            torch.deg2rad(3 * t + 5)),
                     K=make_K(focal * (0.85 + 0.03 * t)))
        if not bool(cam_valid(reference, sc).all() and cam_valid(start, sc).all()):
            continue

        maps = render_instances(sc, reference).cpu().numpy()
        endpoint_score = instance_overlap(maps[0], maps[-1])
        if (maps > 0).any(axis=(1, 2)).all() and endpoint_score["instance_miou"] < 0.90:
            return start, reference, maps, endpoint_score["instance_miou"], width
    return None


def evaluate(scene, sc, initial, target, target_masks, args, pe):
    import torch

    from config import LOGF_T, ROT_T, TRANS_FRAC
    from losses import LOSSES
    from optim import optimize
    from synth_scene import cam_valid, render_batch, render_instances
    from utils import embed, idx_cams, pose_errors

    encoders = {}
    if pe is not None:
        encoders["sim_pe"] = pe.embed
    if args.dino:
        encoders["sim_dino"] = partial(embed, which="dino")
    preview = []
    preview_losses = []
    if args.preview:
        focus_loss = next((name for prefix in ("Soft(", "Hard(", "SoftGrid(")
                           for name in args.losses if name.startswith(prefix)), None)
        preview_losses = list(dict.fromkeys(
            name for name in ("P-MSE" if "P-MSE" in args.losses else args.losses[0], focus_loss)
            if name is not None
        ))

    def display_pixels(rgb):
        return rgb.permute(0, 2, 3, 1).mul(255).round().byte().cpu().numpy()

    target_features = {}
    if encoders or args.preview:
        target_rgb, _ = render_batch(sc["mesh"], target)
        target_features = {name: fn(target_rgb) for name, fn in encoders.items()}
        if args.preview:
            preview.append(("Reference", display_pixels(target_rgb), target_masks,
                            ["Target camera and instance IDs"] * len(target_rgb)))
    center = sc["pts"][:512].mean(0)
    threshold = TRANS_FRAC * (target["t"] - center).norm(dim=1)
    data = dict(cams=initial, gt=target, ctx={"pts": sc["pts"][:512]}, thr_t=threshold)
    target_counts = [np.count_nonzero(np.unique(labels) > 0) for labels in target_masks]

    def evaluate_frames(cam, method, step):
        err = pose_errors(cam, target)
        valid = torch.isfinite(cam["t"]).all(1) & torch.isfinite(cam["R"]).all(dim=(1, 2))
        valid &= torch.isfinite(cam["K"]).all(dim=(1, 2)) & (cam["K"][:, 0, 0] > 0)
        safe = {k: torch.where(valid.reshape(-1, *([1] * (v.ndim - 1))), v, target[k])
                for k, v in cam.items()}
        valid &= cam_valid(safe, sc)
        ids = valid.nonzero(as_tuple=True)[0]
        scores = {}
        show = args.preview and (method == "initial" or method in preview_losses)
        if show:
            images = [None] * len(valid)
            labels = [None] * len(valid)
            captions = [""] * len(valid)
        if len(ids):
            selected = idx_cams(safe, ids)
            masks = render_instances(sc, selected).cpu().numpy()
            similarities = {}
            if encoders or show:
                rgb, _ = render_batch(sc["mesh"], selected)
                similarities = {
                    name: (fn(rgb) * target_features[name][ids]).sum(1).clamp(-1, 1).cpu().numpy()
                    for name, fn in encoders.items()
                }
                if show:
                    pixels = display_pixels(rgb)
            for i, frame in enumerate(ids.tolist()):
                scores[frame] = instance_overlap(masks[i], target_masks[frame])
                scores[frame].update({name: sim[i] for name, sim in similarities.items()})
                if show:
                    images[frame], labels[frame] = pixels[i], masks[i]
                    overlap = scores[frame]["instance_miou"]
                    captions[frame] = f"Instance mIoU {overlap:.3f}" if np.isfinite(overlap) else "Instance mIoU unavailable"
                    if "sim_pe" in scores[frame]:
                        captions[frame] += f"\nPE cosine {scores[frame]['sim_pe']:.3f}"
        if show:
            title = "Starting camera" if method == "initial" else method
            preview.append((title, images, labels, captions))

        success = (err["rot_deg"] < ROT_T) & (err["trans"] < threshold) & (err["logf"] < LOGF_T)
        return pd.DataFrame({
            "scene": scene,
            "loss": method,
            "step": step,
            "frame": np.arange(len(valid)),
            "view_valid": valid.cpu().numpy(),
            "pose_success": success.cpu().numpy(),
            "rotation_error_deg": err["rot_deg"].cpu().numpy(),
            "translation_error_m": err["trans"].cpu().numpy() / sc["unit"],
            "log_focal_error": err["logf"].cpu().numpy(),
            "target_instances": target_counts,
        }).join(pd.DataFrame.from_dict(scores, orient="index"))

    start_scores = evaluate_frames(initial, "initial", 0)
    scores = [start_scores]
    for name in args.losses:
        snaps = []
        optimize(LOSSES[name][0], data, args.lr, steps=args.steps, snaps=snaps, snap_every=args.steps)
        scores.append(evaluate_frames(snaps[-1], name, args.steps))
    if preview:
        save_preview(args.out / "previews", scene, preview, args.steps)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/trajectory"))
    parser.add_argument("--scenes", type=int, nargs="+", default=[10, 11, 12])
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--losses", nargs="+", default=DEFAULT_LOSSES)
    parser.add_argument("--skip-pe", action="store_true", help="Run without loading the optional PE checkpoint")
    parser.add_argument("--dino", action="store_true", help="Also score frames with DINOv2")
    parser.add_argument("--preview", action="store_true", help="Save a comparison GIF and PNG per scene")
    args = parser.parse_args()
    if args.frames < 3 or args.steps < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("Use at least three frames, a positive step count, and a finite positive learning rate")

    from config import dev, seed_all
    from losses import LOSSES
    from perception_metric import PE_CHECKPOINT, PerceptionEncoder
    from synth_scene import make_scene

    args.losses = list(dict.fromkeys(args.losses))
    args.scenes = list(dict.fromkeys(args.scenes))
    unknown = set(args.losses) - LOSSES.keys()
    if unknown:
        parser.error(f"Unknown camera loss names: {', '.join(sorted(unknown))}")

    seed_all(0)
    pe = None if args.skip_pe else PerceptionEncoder(dev)
    tables, accepted, rejected = [], [], []
    for scene in args.scenes:
        sc = make_scene(scene)
        trajectory = make_trajectory(sc, np.random.default_rng(9000 + scene), args.frames)
        if trajectory is None:
            rejected.append(scene)
            print(f"Scene {scene}: no valid trajectory with sufficient endpoint mask change")
            continue
        initial, target, masks, endpoint_iou, width = trajectory
        tables.extend(evaluate(scene, sc, initial, target, masks, args, pe))
        accepted.append(dict(scene=scene, endpoint_instance_miou=endpoint_iou, half_width_m=width))
        print(f"Scene {scene}: {args.frames} frames, endpoint instance mIoU {endpoint_iou:.3f}")

    if not tables:
        raise RuntimeError("No requested scenes produced a usable trajectory")
    args.out.mkdir(parents=True, exist_ok=True)
    data = pd.concat(tables, ignore_index=True)
    for col in ("instance_miou", "instance_dice", "instance_micro_iou", "instances_in_union", "valid_pixels"):
        if col not in data:
            data[col] = np.nan
    data.to_csv(args.out / "frames.csv", index=False)
    metric_columns = ["view_valid", "pose_success", "rotation_error_deg", "translation_error_m", "log_focal_error",
                      "instance_miou", "instance_dice", "instance_micro_iou"]
    metric_columns.extend(col for col in ("sim_pe", "sim_dino") if col in data)
    summary = data.groupby(["scene", "loss"], sort=False)[metric_columns].mean()
    summary["frames_with_instance_score"] = data.groupby(["scene", "loss"], sort=False).instance_miou.count()
    summary.to_csv(args.out / "summary_by_scene.csv")
    metadata = dict(frames=args.frames, steps=args.steps, lr=args.lr, losses=args.losses, accepted=accepted,
                    rejected=rejected, pe_checkpoint=None if args.skip_pe else PE_CHECKPOINT, dino=args.dino,
                    preview=args.preview)
    (args.out / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
