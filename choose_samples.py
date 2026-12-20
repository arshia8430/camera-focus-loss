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

    gt_keys = sorted(views.keys(), key=int)
    invalid = [
        k for k in gt_keys
        if int(k) < 0 or int(k) >= len(cameras)
    ]
    if invalid:
        raise ValueError(f"Invalid GT indices: {invalid}")

    output_path = Path(args.out)
    data = RenderedCameras(args, ex)

    app = SimpleNamespace(scenarios=[], td=None, rd=None)

    def fov_deg(idx):
        return math.degrees(float(cameras[int(idx)]["fov_y"]))

    def camera_label(idx, prefix="Cam"):
        return (
            f"{prefix} {idx} | "
            f"FOV {fov_deg(idx):.1f}°"
        )

    def gt_choices():
        return [
            (camera_label(int(k), "GT"), int(k))
            for k in gt_keys
        ]

    def src_choices(gt_idx):
        gt_idx = int(gt_idx)
        return [
            (camera_label(i, "SRC"), i)
            for i in range(len(cameras))
            if i != gt_idx
        ]

    def points_for(gt_idx):
        return np.asarray(
            views[str(int(gt_idx))]["points_scene"],
            dtype=np.float64
        )

    def preview(gt_idx, src_idx):
        if gt_idx is None or src_idx is None:
            return None, "Select both a GT camera and a sample camera."

        gt_idx = int(gt_idx)
        src_idx = int(src_idx)

        if gt_idx not in [int(k) for k in gt_keys]:
            return None, f"GT camera {gt_idx} has no saved 3D points."

        if gt_idx == src_idx:
            return None, "GT and sample cameras must be different."

        points = points_for(gt_idx)

        gt_image, gt_visible = data.draw(
            gt_idx, points, f"GT {gt_idx}"
        )
        src_image, src_visible = data.draw(
            src_idx, points, f"SRC {src_idx}"
        )

        combined = np.concatenate(
            [gt_image, src_image], axis=1
        )

        td, rd = relative_to(data.c2w, gt_idx)

        info = (
            f"### Current scenario\n"
            f"- **GT:** {gt_idx} | FOV {fov_deg(gt_idx):.1f}°\n"
            f"- **Sample:** {src_idx} | "
            f"FOV {fov_deg(src_idx):.1f}°\n"
            f"- **Translation distance:** {td[src_idx]:.4f}\n"
            f"- **Rotation difference:** {rd[src_idx]:.2f}°\n"
            f"- **Points visible in GT:** "
            f"{gt_visible}/{len(points)}\n"
            f"- **Points visible in Sample:** "
            f"{src_visible}/{len(points)}\n\n"
            "The same 3D world-space points are projected into both views."
        )

        return combined, info

    def on_gt_change(gt_idx):
        choices = src_choices(gt_idx)
        src_idx = choices[0][1] if choices else None
        image, info = preview(gt_idx, src_idx)

        return (
            gr.update(choices=choices, value=src_idx),
            image,
            info
        )

    def on_src_change(gt_idx, src_idx):
        image, info = preview(gt_idx, src_idx)
        return image, info

    def scenario_choices():
        return [
            (
                f"#{i + 1} | GT {s['gt_idx']} → SRC {s['src_idx']}",
                i
            )
            for i, s in enumerate(app.scenarios)
        ]

    def scenario_summary():
        if not app.scenarios:
            return "No scenarios added yet."

        rows = [
            "| # | GT | Sample | Translation | Rotation |",
            "|---:|---:|---:|---:|---:|"
        ]

        for i, s in enumerate(app.scenarios, start=1):
            rows.append(
                f"| {i} | {s['gt_idx']} | {s['src_idx']} | "
                f"{s['trans_dist']:.4f} | {s['rot_deg']:.2f}° |"
            )

        return "\n".join(rows)

    def add_scenario(gt_idx, src_idx):
        if gt_idx is None or src_idx is None:
            return (
                scenario_summary(),
                gr.update(choices=scenario_choices(), value=None),
                "Select both cameras first."
            )

        gt_idx = int(gt_idx)
        src_idx = int(src_idx)

        if gt_idx == src_idx:
            return (
                scenario_summary(),
                gr.update(choices=scenario_choices(), value=None),
                "GT and sample must be different."
            )

        if str(gt_idx) not in views:
            return (
                scenario_summary(),
                gr.update(choices=scenario_choices(), value=None),
                f"No 3D points are available for GT {gt_idx}."
            )

        td, rd = relative_to(data.c2w, gt_idx)
        rec = views[str(gt_idx)]

        scenario = {
            "gt_idx": gt_idx,
            "src_idx": src_idx,
            "trans_dist": float(td[src_idx]),
            "rot_deg": float(rd[src_idx]),
            "gt": {
                "c2w": cameras[gt_idx]["c2w"],
                "fov_y": cameras[gt_idx]["fov_y"]
            },
            "src": {
                "c2w": cameras[src_idx]["c2w"],
                "fov_y": cameras[src_idx]["fov_y"]
            },
            "points_ply": rec["points_ply"],
            "points_scene": rec["points_scene"],
            "center_ply": rec["center_ply"],
            "radius_ply": rec["radius_ply"]
        }

        app.scenarios.append(scenario)
        choices = scenario_choices()

        message = (
            f"Added scenario #{len(app.scenarios)}: "
            f"GT {gt_idx} → SRC {src_idx}."
        )

        return (
            scenario_summary(),
            gr.update(
                choices=choices,
                value=len(app.scenarios) - 1
            ),
            message
        )

    def remove_scenario(selected_idx):
        if selected_idx is None:
            return (
                scenario_summary(),
                gr.update(choices=scenario_choices(), value=None),
                "Select a scenario to remove."
            )

        selected_idx = int(selected_idx)

        if not 0 <= selected_idx < len(app.scenarios):
            return (
                scenario_summary(),
                gr.update(choices=scenario_choices(), value=None),
                "Invalid scenario selection."
            )

        removed = app.scenarios.pop(selected_idx)
        choices = scenario_choices()

        new_value = (
            min(selected_idx, len(app.scenarios) - 1)
            if app.scenarios else None
        )

        return (
            scenario_summary(),
            gr.update(choices=choices, value=new_value),
            f"Removed GT {removed['gt_idx']} → SRC {removed['src_idx']}."
        )

    def save_all():
        if not app.scenarios:
            return "Nothing to save. Add at least one scenario first."

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(
            output_path.suffix + ".tmp"
        )

        with tmp.open("w", encoding="utf-8") as f:
            json.dump(app.scenarios, f, indent=2)

        tmp.replace(output_path)

        return (
            f"Saved **{len(app.scenarios)} scenarios** to "
            f"`{output_path.resolve()}`."
        )

    initial_gt = int(gt_keys[0])
    initial_src = next(
        i for i in range(len(cameras)) if i != initial_gt
    ) if len(cameras) > 1 else None

    with gr.Blocks(title="Camera Scenario Builder") as demo:
        gr.Markdown(
            "# Camera Scenario Builder\n"
            "Choose any GT camera with saved 3D points and any "
            "different source camera. Add as many pairs as you need, "
            "then save them all into one JSON file."
        )

        with gr.Row():
            with gr.Column(scale=1):
                gt_dropdown = gr.Dropdown(
                    choices=gt_choices(),
                    value=initial_gt,
                    label="GT Camera",
                    interactive=True
                )

                src_dropdown = gr.Dropdown(
                    choices=src_choices(initial_gt),
                    value=initial_src,
                    label="Sample / Source Camera",
                    interactive=True
                )

                add_btn = gr.Button(
                    "Add Scenario",
                    variant="primary"
                )

                status = gr.Markdown(
                    "Choose cameras and preview the pair."
                )

            with gr.Column(scale=2):
                image = gr.Image(
                    type="numpy",
                    interactive=False,
                    label="GT (left) | Sample (right)"
                )

        gr.Markdown("## Scenario collection")

        summary = gr.Markdown(
            "No scenarios added yet."
        )

        with gr.Row():
            scenario_dropdown = gr.Dropdown(
                choices=[],
                value=None,
                label="Scenario to remove",
                interactive=True
            )
            remove_btn = gr.Button("Remove Selected")

        with gr.Row():
            save_btn = gr.Button(
                "Save All Scenarios to JSON",
                variant="primary"
            )

        save_status = gr.Markdown()

        gt_dropdown.change(
            fn=on_gt_change,
            inputs=[gt_dropdown],
            outputs=[src_dropdown, image, status]
        )

        src_dropdown.change(
            fn=on_src_change,
            inputs=[gt_dropdown, src_dropdown],
            outputs=[image, status]
        )

        add_btn.click(
            fn=add_scenario,
            inputs=[gt_dropdown, src_dropdown],
            outputs=[summary, scenario_dropdown, save_status]
        )

        remove_btn.click(
            fn=remove_scenario,
            inputs=[scenario_dropdown],
            outputs=[summary, scenario_dropdown, save_status]
        )

        save_btn.click(
            fn=save_all,
            inputs=[],
            outputs=[save_status]
        )

        demo.load(
            fn=preview,
            inputs=[gt_dropdown, src_dropdown],
            outputs=[image, status]
        )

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
