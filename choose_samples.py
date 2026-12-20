"""choose_samples.py

Choose one or more source cameras for every GT view whose 3D object points
were saved by pick_object_points.py (per-view mode).

Example:
    python -u choose_samples.py --ply scene.ply --cams cams.json \
        --points object_points.json --name scene1 \
        --out pairs_selected.json --share

The camera indices (gt_idx/src_idx) refer to the original indices in cams.json.
The points JSON must have the v2 structure:
    {"scenes": {"scene1": {"views": {"0": {
        "points_scene": [...], "points_ply": [...],
        "center_ply": [...], "radius_ply": ...
    }}}}}

The GT panel shows the picked points projected back into the GT camera.
The candidate panel shows those exact same world-space points projected into
the candidate camera.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

COLORS = [
    (230, 25, 75), (60, 180, 75), (0, 130, 200),
    (245, 130, 48), (145, 30, 180), (70, 240, 240)
]
SORTS = ["cam index", "translation distance", "rotation angle"]


def to_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def load_cameras(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        if "cameras" in data:
            data = data["cameras"]
        elif "cams" in data:
            data = data["cams"]
        else:
            raise ValueError(
                f"{path}: expected a camera list or an object with 'cameras'/'cams'."
            )
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: camera JSON must contain a non-empty list.")
    for i, cam in enumerate(data):
        if not isinstance(cam, dict) or "c2w" not in cam or "fov_y" not in cam:
            raise ValueError(
                f"{path}: camera {i} must contain 'c2w' and 'fov_y'."
            )
        if np.asarray(cam["c2w"]).shape != (4, 4):
            raise ValueError(f"{path}: camera {i} c2w must be a 4x4 matrix.")
    return data


def project(K, R, t, X):
    """Project world point X (scene units) to image coordinates and camera z."""
    Xc = R.T @ (X - t)
    z = float(Xc[2])
    if not np.isfinite(z) or abs(z) < 1e-12:
        return np.nan, np.nan, z
    u = K[0, 0] * Xc[0] / z + K[0, 2]
    v = K[1, 1] * Xc[1] / z + K[1, 2]
    return float(u), float(v), z


def relative_to(c2w, gt_idx):
    """Raw c2w translation distance and relative rotation angle in degrees."""
    T = c2w[:, :3, 3]
    R = c2w[:, :3, :3]
    td = np.linalg.norm(T - T[gt_idx], axis=1)
    # trace(R_gt^T R_i)
    tr = np.einsum("ij,nij->n", R[gt_idx].T, R)
    rd = np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))
    return td, rd


class RenderedCameras:
    """Load the PLY and render every camera in cams.json in small batches."""

    def __init__(self, args, ex):
        self.cams = load_cameras(args.cams)
        self.c2w = np.asarray([c["c2w"] for c in self.cams], dtype=np.float64)
        self.unit = args.unit
        self.res = int(args.res)
        self.IMG = int(ex.IMG)
        self.scale = self.res / self.IMG

        print(
            f"Loading {args.ply}; rendering {len(self.cams)} cameras "
            f"at {self.res}px ...", flush=True
        )
        gaussians = ex.load_gaussians(args.ply)
        camera_batch = ex.cams_from_poses(self.cams, self.unit)

        self.K, self.R, self.t = (
            to_np(camera_batch[k]).astype(np.float64)
            for k in ("K", "R", "t")
        )

        images = []
        batch_size = max(1, int(args.batch_size))
        for start in range(0, len(self.cams), batch_size):
            chunk = {
                k: v[start:start + batch_size]
                for k, v in camera_batch.items()
            }
            rendered, _ = ex.render(
                gaussians, chunk, self.unit, res=self.res, depth=False
            )
            rendered = to_np(rendered)
            rendered = np.nan_to_num(
                rendered, nan=0.5, posinf=1.0, neginf=0.0
            )
            images.append(
                (rendered.transpose(0, 2, 3, 1) * 255)
                .clip(0, 255).astype(np.uint8)
            )
            print(
                f"  rendered {min(start + batch_size, len(self.cams))}"
                f"/{len(self.cams)}", flush=True
            )

        self.rgb = np.concatenate(images, axis=0)
        del gaussians
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def draw(self, cam_idx, points_scene, label):
        """Draw projected 3D points on a camera render; return image and count."""
        im = Image.fromarray(self.rgb[cam_idx].copy())
        draw = ImageDraw.Draw(im)
        projected = []

        for point in points_scene:
            u, v, z = project(
                self.K[cam_idx], self.R[cam_idx], self.t[cam_idx], point
            )
            visible = (
                np.isfinite(u) and np.isfinite(v) and z > 1e-3
                and 0 <= u < self.IMG and 0 <= v < self.IMG
            )
            if visible:
                projected.append((u * self.scale - 0.5,
                                  v * self.scale - 0.5))
            else:
                projected.append(None)

        for a in range(len(projected)):
            for b in range(a + 1, len(projected)):
                if projected[a] is not None and projected[b] is not None:
                    draw.line(
                        [projected[a], projected[b]],
                        fill=(255, 255, 255), width=max(1, self.res // 512)
                    )

        radius = max(5, self.res // 90)
        for i, xy in enumerate(projected):
            if xy is None:
                continue
            x, y = xy
            draw.ellipse(
                [x-radius, y-radius, x+radius, y+radius],
                fill=COLORS[i % len(COLORS)],
                outline=(255, 255, 255), width=2
            )
            draw.text((x + radius + 2, y - radius - 2),
                      str(i + 1), fill=(255, 255, 255))

        draw.rectangle([0, 0, min(self.res, 8 * len(label) + 12), 19],
                       fill=(0, 0, 0))
        draw.text((6, 3), label, fill=(255, 255, 255))
        return np.asarray(im), sum(p is not None for p in projected)


def load_points_file(path, scene_name):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict) or not isinstance(data.get("scenes"), dict):
        raise ValueError(
            f"{path}: expected the v2 output from pick_object_points.py "
            "with a top-level 'scenes' object."
        )

    scenes = data["scenes"]
    if scene_name is None:
        if len(scenes) != 1:
            raise ValueError(
                f"--name is required; scenes found in {path}: {list(scenes)}"
            )
        scene_name = next(iter(scenes))

    if scene_name not in scenes:
        raise ValueError(
            f"Scene {scene_name!r} not found in {path}. "
            f"Available scenes: {list(scenes)}"
        )

    views = scenes[scene_name].get("views")
    if not isinstance(views, dict) or not views:
        raise ValueError(
            f"Scene {scene_name!r} has no per-view points. "
            "Run pick_object_points.py without --per-scene."
        )

    # Validate each view before launching the UI.
    for gt_key, rec in views.items():
        for field in ("points_scene", "points_ply", "center_ply", "radius_ply"):
            if field not in rec:
                raise ValueError(
                    f"View gt_idx={gt_key} is missing field {field!r}."
                )
        points = np.asarray(rec["points_scene"], dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError(
                f"View gt_idx={gt_key}: points_scene must be a non-empty Nx3 list."
            )

    return scene_name, views


def build_app(args, ex):
    import gradio as gr

    scene_name, views = load_points_file(args.points, args.name)
    cameras = load_cameras(args.cams)

    # Keys are original indices into cams.json, not positions in a filtered list.
    gt_keys = sorted(views.keys(), key=lambda x: int(x))
    invalid = [k for k in gt_keys if int(k) < 0 or int(k) >= len(cameras)]
    if invalid:
        raise ValueError(
            f"Invalid gt_idx values in points JSON: {invalid}. "
            f"cams.json contains {len(cameras)} cameras."
        )

    output_path = Path(args.out)
    if output_path.exists() and not args.redo:
        with output_path.open("r", encoding="utf-8") as f:
            results = json.load(f)
        if not isinstance(results, list):
            raise ValueError(
                f"{output_path} must contain a JSON list (pairs format). "
                "Use another --out path or --redo."
            )
    else:
        results = []

    done = {str(item["gt_idx"]) for item in results if "gt_idx" in item}
    todo = [k for k in gt_keys if k not in done]
    if done:
        print(
            f"Already saved GTs skipped: {sorted(done, key=int)} "
            "(use --redo to start over)", flush=True
        )
    if not todo:
        print(f"Nothing to do: all GT views are already saved in {output_path}.")
        return None

    data = RenderedCameras(args, ex)
    app = SimpleNamespace(
        gi=0, selected=[], order=[], sort=SORTS[0], td=None, rd=None
    )

    def current_key():
        return todo[app.gi] if app.gi < len(todo) else None

    def prepare_candidates():
        key = current_key()
        if key is None:
            app.order = []
            return
        gt = int(key)
        app.td, app.rd = relative_to(data.c2w, gt)
        candidates = [i for i in range(len(cameras)) if i != gt]
        if app.sort == SORTS[1]:
            candidates.sort(key=lambda i: (app.td[i], i))
        elif app.sort == SORTS[2]:
            candidates.sort(key=lambda i: (app.rd[i], i))
        app.order = candidates

    def fov_deg(idx):
        return math.degrees(float(cameras[idx]["fov_y"]))

    def selected_markdown():
        if not app.selected:
            return "_No samples added for this GT yet._"
        rows = [
            "| src_idx | trans_dist | rot_deg | fov_y (deg) |",
            "|---:|---:|---:|---:|"
        ]
        for idx in app.selected:
            rows.append(
                f"| {idx} | {app.td[idx]:.4f} | "
                f"{app.rd[idx]:.2f} | {fov_deg(idx):.1f} |"
            )
        return "\n".join(rows)

    def status(pos, visible=None, extra=""):
        key = current_key()
        if key is None:
            return f"**All done.** Output: `{output_path}`"
        gt = int(key)
        candidate = app.order[int(np.clip(pos, 0, len(app.order) - 1))]
        n_points = len(views[key]["points_scene"])
        visible_text = (
            f" · visible in candidate: **{visible}/{n_points}**"
            if visible is not None else ""
        )
        old = (
            f"  \nPreviously selected src indices: "
            f"{sorted(set(p['src_idx'] for p in results if p.get('gt_idx') == gt))}"
            if results else ""
        )
        msg = (
            f"**GT {app.gi + 1}/{len(todo)} — gt_idx {gt}** "
            f"(fov {fov_deg(gt):.1f}°)  \n"
            f"Candidate **src_idx {candidate}** "
            f"(fov {fov_deg(candidate):.1f}°) · "
            f"translation {app.td[candidate]:.4f} · "
            f"rotation {app.rd[candidate]:.2f}°"
            f"{visible_text}"
        )
        if candidate in app.selected:
            msg += " · **ALREADY ADDED**"
        return msg + old + (f"  \n\n{extra}" if extra else "")

    def render_view(pos, extra=""):
        key = current_key()
        if key is None:
            blank = np.full((args.res, args.res * 2, 3), 190, np.uint8)
            return blank, "**All done.**", selected_markdown(), gr.update()

        pos = int(np.clip(pos, 0, len(app.order) - 1))
        gt = int(key)
        src = app.order[pos]
        points = np.asarray(views[key]["points_scene"], dtype=np.float64)

        # Crucial: use the same picked world points in both camera projections.
        gt_image, gt_visible = data.draw(gt, points, f"GT cam {gt}")
        src_image, src_visible = data.draw(src, points, f"SRC cam {src}")
        combined = np.concatenate([gt_image, src_image], axis=1)

        info = status(pos, src_visible, extra)
        info += f"  \nPoints visible in GT: **{gt_visible}/{len(points)}**"
        return combined, info, selected_markdown(), gr.update()

    def slider_update():
        return gr.update(
            minimum=0,
            maximum=max(0, len(app.order) - 1),
            value=0,
            step=1
        )

    def on_sort(mode, pos):
        old_cam = app.order[int(pos)] if app.order else None
        app.sort = mode
        prepare_candidates()
        new_pos = app.order.index(old_cam) if old_cam in app.order else 0
        image, info, chosen, _ = render_view(new_pos)
        return image, info, chosen, gr.update(value=new_pos)

    def on_add(pos):
        if app.order:
            src = app.order[int(np.clip(pos, 0, len(app.order) - 1))]
            if src not in app.selected:
                app.selected.append(src)
        return render_view(pos)

    def on_remove(pos):
        if app.selected:
            app.selected.pop()
        return render_view(pos)

    def advance():
        app.gi += 1
        app.selected = []
        prepare_candidates()

    def on_save(pos):
        key = current_key()
        if key is None:
            return render_view(0)
        if not app.selected:
            return render_view(pos, "Add at least one sample before saving.")

        gt = int(key)
        rec = views[key]
        for src in app.selected:
            results.append({
                "gt_idx": gt,
                "src_idx": int(src),
                "trans_dist": float(app.td[src]),
                "rot_deg": float(app.rd[src]),
                "gt": {
                    "c2w": cameras[gt]["c2w"],
                    "fov_y": cameras[gt]["fov_y"]
                },
                "src": {
                    "c2w": cameras[src]["c2w"],
                    "fov_y": cameras[src]["fov_y"]
                },
                "points_ply": rec["points_ply"],
                "points_scene": rec["points_scene"],
                "center_ply": rec["center_ply"],
                "radius_ply": rec["radius_ply"]
            })

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(output_path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        tmp.replace(output_path)

        n_saved = len(app.selected)
        advance()
        image, info, chosen, _ = render_view(
            0, f"Saved {n_saved} pair(s) for gt_idx {gt}."
        )
        return image, info, chosen, slider_update()

    def on_skip(pos):
        skipped_gt = current_key()
        advance()
        image, info, chosen, _ = render_view(
            0, f"Skipped gt_idx {skipped_gt}; no pairs were written for it."
        )
        return image, info, chosen, slider_update()

    prepare_candidates()
    with gr.Blocks(title="Choose sample cameras") as demo:
        gr.Markdown(
            "## Choose source cameras for each GT view\n"
            "The **left** panel is the GT camera with the picked 3D points "
            "projected onto it. The **right** panel is the current candidate "
            "camera with those **same world-space points** projected into it. "
            "Point colours and numbers correspond between the two panels."
        )
        image = gr.Image(
            type="numpy", interactive=False, label="GT view | candidate source view"
        )
        info = gr.Markdown()
        slider = gr.Slider(
            minimum=0, maximum=max(0, len(app.order) - 1),
            value=0, step=1, label="Candidate camera"
        )
        sort = gr.Radio(
            choices=SORTS, value=SORTS[0], label="Sort candidates by"
        )
        with gr.Row():
            add_btn = gr.Button("Add this sample", variant="secondary")
            remove_btn = gr.Button("Remove last sample")
        with gr.Row():
            save_btn = gr.Button("Save GT & next", variant="primary")
            skip_btn = gr.Button("Skip GT")
        chosen = gr.Markdown()

        outputs = [image, info, chosen, slider]
        demo.load(lambda: render_view(0), None, outputs)
        slider.change(render_view, slider, outputs)
        sort.change(on_sort, [sort, slider], outputs)
        add_btn.click(on_add, slider, outputs)
        remove_btn.click(on_remove, slider, outputs)
        save_btn.click(on_save, slider, outputs)
        skip_btn.click(on_skip, slider, outputs)

    return demo


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ply", required=True)
    parser.add_argument("--cams", required=True,
                        help="camera JSON: list of {c2w, fov_y}")
    parser.add_argument("--points", required=True,
                        help="v2 JSON from pick_object_points.py")
    parser.add_argument("--name", default=None,
                        help="scene name in points JSON; optional if only one scene")
    parser.add_argument("--unit", type=float, default=None,
                        help="scene units per PLY unit; defaults to exp9.UNIT_DEFAULT")
    parser.add_argument("--out", default="pairs_selected.json")
    parser.add_argument("--res", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--redo", action="store_true",
                        help="ignore existing output and start from the first GT")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    if args.res <= 0 or args.batch_size <= 0:
        parser.error("--res and --batch-size must be positive")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import exp9 as ex
    if args.unit is None:
        args.unit = ex.UNIT_DEFAULT

    demo = build_app(args, ex)
    if demo is None:
        return
    demo.launch(share=args.share, server_port=args.port)
    print(f"JSON saved to: {Path(args.out).resolve()}", flush=True)


if __name__ == "__main__":
    main()
