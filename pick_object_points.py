"""pick_object_points.py

Pick 3-D world-space points from rendered GT camera views.

Supported inputs:
  1) Old pairs.json:
       python pick_object_points.py --ply scene.ply --pairs pairs.json --name scene1
  2) Direct camera JSON (a list of {"c2w": ..., "fov_y": ...}):
       python pick_object_points.py --ply scene.ply --cams "cams (1).json" --name scene1
  3) Manifest:
       python pick_object_points.py --manifest manifest.json

The output format remains v2/per_view by default.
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


# ======================================================================================
# Camera geometry
# Cameras live in the scene frame: t in scene units, R = camera-to-world rotation.
# ======================================================================================

def to_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def unproject(K, R, t, u, v, depth):
    """Pixel (u, v) and camera-z depth -> world point in scene units."""
    q = np.array([
        (u - K[0, 2]) / K[0, 0],
        (v - K[1, 2]) / K[1, 1],
        1.0
    ])
    return t + depth * (R @ q)


def project(K, R, t, X):
    """World point -> (u, v, z) in the image frame."""
    Xc = R.T @ (X - t)
    z = Xc[2]
    if abs(z) < 1e-12:
        return np.nan, np.nan, z
    return (
        K[0, 0] * Xc[0] / z + K[0, 2],
        K[1, 1] * Xc[1] / z + K[1, 2],
        z
    )


def sample_depth(D, x, y, r=2):
    """Median non-zero depth in a small window."""
    h, w = D.shape[:2]
    p = D[max(0, y-r):min(h, y+r+1), max(0, x-r):min(w, x+r+1)]
    p = p[p > 0]
    return float(np.median(p)) if p.size else 0.0


def _camera_from_record(record):
    """Normalize a direct camera record to the old pairs.json GT format."""
    if "gt" in record:
        return record["gt"]
    if "c2w" in record and "fov_y" in record:
        return record
    raise ValueError(
        "Camera record must contain either 'gt' or both 'c2w' and 'fov_y'."
    )


def gt_groups(records):
    """Group identical GT cameras; return [(original_index_as_str, indices)]."""
    groups = {}
    for i, record in enumerate(records):
        cam = _camera_from_record(record)
        key = (
            tuple(np.round(np.asarray(cam["c2w"], dtype=np.float64).ravel(), 5))
            + (round(float(cam["fov_y"]), 5),)
        )
        groups.setdefault(key, []).append(i)

    result = []
    for indices in groups.values():
        # Keep the original camera index as the view key.
        result.append((str(records[indices[0]].get("gt_idx", indices[0])), indices))
    return result


# ======================================================================================
# Input loading
# ======================================================================================

def load_camera_records(path):
    """Load direct camera JSON. Also accepts {'cameras': [...]} / {'cams': [...]}."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        if "cameras" in data:
            data = data["cameras"]
        elif "cams" in data:
            data = data["cams"]
        else:
            raise ValueError(
                "Camera JSON must be a list, or a dict containing 'cameras'/'cams'."
            )

    if not isinstance(data, list):
        raise ValueError("Camera JSON must contain a list of camera records.")

    for i, cam in enumerate(data):
        if not isinstance(cam, dict):
            raise ValueError(f"Camera record {i} is not a JSON object.")
        _camera_from_record(cam)

    return data


def load_items(args, ex):
    """Build the same item structure for manifest, pairs, and direct-camera input."""
    if args.cams:
        if not args.ply:
            raise ValueError("--ply is required when using --cams.")
        if args.pairs:
            raise ValueError("Use either --cams or --pairs, not both.")

        # Validate now, so malformed camera JSON fails before the Gradio app starts.
        load_camera_records(args.cams)
        return [{
            "name": args.name or Path(args.ply).stem,
            "ply": args.ply,
            "cams": args.cams,
            "unit": args.unit if args.unit is not None else ex.UNIT_DEFAULT
        }]

    if args.manifest:
        return ex.load_manifest(args)

    if args.ply and args.pairs:
        return ex.load_manifest(args)

    raise ValueError(
        "Provide --manifest, or --ply with --pairs, or --ply with --cams."
    )


# ======================================================================================
# Scene loading and rendering
# ======================================================================================

class Scene:
    def __init__(self, item, args, ex, pending=None):
        self.name = item["name"]
        self.unit = float(item.get("unit", args.unit))

        # Direct cams JSON or legacy pairs JSON.
        if item.get("cams"):
            records = load_camera_records(item["cams"])
            # Store original camera indices explicitly.
            records = [
                {**record, "gt_idx": record.get("gt_idx", i)}
                for i, record in enumerate(records)
            ]
        else:
            with open(item["pairs"], "r", encoding="utf-8") as f:
                records = json.load(f)

        groups = gt_groups(records)

        if args.per_view:
            if pending is not None:
                groups = [g for g in groups if g[0] in pending]
        elif len(groups) > args.max_views:
            selected = np.linspace(0, len(groups) - 1, args.max_views)
            groups = [groups[int(round(k))] for k in selected]

        self.keys = [g[0] for g in groups]
        self.view_pairs = [g[1] for g in groups]
        self.views = [g[1][0] for g in groups]
        poses = [_camera_from_record(records[i]) for i in self.views]

        print(f"[{self.name}] loading {item['ply']} ...", flush=True)
        G = ex.load_gaussians(item["ply"])
        cams = ex.cams_from_poses(poses, self.unit)

        self.K, self.R, self.t = (
            to_np(cams[k]).astype(np.float64) for k in ("K", "R", "t")
        )

        self.res = args.res
        self.s = args.res / ex.IMG
        rgb, dep = [], []

        for i in range(0, len(self.views), 4):
            chunk = {k: v[i:i+4] for k, v in cams.items()}
            im, d = ex.render(G, chunk, self.unit, res=self.res, depth=True)
            im = to_np(im)

            if not np.isfinite(im).all():
                bad = int((~np.isfinite(im)).sum())
                print(
                    f"  WARNING: {bad} non-finite colour values in views "
                    f"{i}..{i+3} (replaced)",
                    flush=True
                )
                im = np.nan_to_num(im, nan=0.5, posinf=1.0, neginf=0.0)

            rgb.append(
                (im.transpose(0, 2, 3, 1) * 255)
                .clip(0, 255).astype(np.uint8)
            )
            dep.append(to_np(d).astype(np.float32))

        if not rgb:
            raise RuntimeError(
                f"No unsaved views to render for scene '{self.name}'."
            )

        self.rgb = np.concatenate(rgb, axis=0)
        self.depth = np.concatenate(dep, axis=0)

        for k in range(len(self.views)):
            cam_pos_ply = np.round(self.t[k] / self.unit, 2).tolist()
            fov_deg = math.degrees(
                2 * math.atan(0.5 * ex.IMG / self.K[k, 0, 0])
            )
            print(
                f"  view {k} (gt_idx {self.keys[k]}, "
                f"camera indices {self.view_pairs[k]}): "
                f"cam at {cam_pos_ply} (PLY units), "
                f"fov_y={fov_deg:.1f} deg, "
                f"mean rgb={self.rgb[k].mean():.0f}/255, "
                f"surface hit={100 * (self.depth[k] > 0).mean():.0f}%",
                flush=True
            )

        if args.debug:
            n = len(self.views)
            tiles = []
            for start in range(0, n, 4):
                batch = list(self.rgb[start:start+4])
                batch += [np.zeros_like(self.rgb[0])] * (4 - len(batch))
                tiles.append(np.concatenate(batch, axis=1))
            sheet = np.concatenate(tiles, axis=0)
            Image.fromarray(sheet).resize(
                (max(1, sheet.shape[1] // 3), max(1, sheet.shape[0] // 3))
            ).save(f"debug_{self.name}.png")
            print(f"  saved debug_{self.name}.png", flush=True)

        del G
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        # Each item: view index, pixel, depth, X (scene units).
        self.picks = []

    def add_click(self, view_index, x, y):
        x = int(np.clip(x, 0, self.res - 1))
        y = int(np.clip(y, 0, self.res - 1))
        depth = sample_depth(self.depth[view_index], x, y)

        if depth <= 0:
            return "No surface under that pixel (background). Click on the object."

        u_img = (x + 0.5) / self.s
        v_img = (y + 0.5) / self.s
        X = unproject(
            self.K[view_index], self.R[view_index], self.t[view_index],
            u_img, v_img, depth
        )
        self.picks.append({
            "view": view_index,
            "pixel": [u_img, v_img],
            "depth": depth,
            "X": X
        })
        return ""

    def annotated(self, view_index):
        im = Image.fromarray(self.rgb[view_index].copy())
        draw = ImageDraw.Draw(im)
        projected = []

        for pick in self.picks:
            u, v, z = project(
                self.K[view_index], self.R[view_index], self.t[view_index],
                pick["X"]
            )
            if np.isfinite(u) and np.isfinite(v) and z > 1e-3:
                projected.append((u * self.s - 0.5, v * self.s - 0.5))
            else:
                projected.append(None)

        if len(projected) >= 4:
            for a in range(len(projected)):
                for b in range(a + 1, len(projected)):
                    if projected[a] is not None and projected[b] is not None:
                        draw.line(
                            [projected[a], projected[b]],
                            fill=(255, 255, 255), width=1
                        )

        for i, point in enumerate(projected):
            if point is None:
                continue
            x, y = point
            r = max(5, self.res // 90)
            draw.ellipse(
                [x-r, y-r, x+r, y+r],
                fill=COLORS[i % len(COLORS)],
                outline=(255, 255, 255),
                width=2
            )
            draw.text((x+r+2, y-r-2), str(i+1), fill=(255, 255, 255))

        return np.asarray(im)

    def record(self, view_index=None):
        X_scene = np.stack([p["X"] for p in self.picks])
        P_ply = X_scene / self.unit
        center = P_ply.mean(axis=0)

        rec = {
            "unit": self.unit,
            "points_ply": P_ply.tolist(),
            "points_scene": X_scene.tolist(),
            "center_ply": center.tolist(),
            "radius_ply": float(
                np.linalg.norm(P_ply - center, axis=1).mean()
            ),
            "picks": [
                {
                    # In direct-cameras mode this is the original camera index.
                    "pair": int(self.views[p["view"]]),
                    "pixel": [float(a) for a in p["pixel"]],
                    "depth_scene": float(p["depth"])
                }
                for p in self.picks
            ]
        }

        if view_index is not None:
            rec = {
                "gt_idx": self.keys[view_index],
                "pairs": [int(i) for i in self.view_pairs[view_index]],
                **rec
            }

        return rec


# ======================================================================================
# UI helpers
# ======================================================================================

def placeholder(res, message):
    im = Image.new("RGB", (res, res), (200, 200, 200))
    ImageDraw.Draw(im).text((res // 20, res // 2), message, fill=(0, 0, 0))
    return np.asarray(im)


def coplanar_warning(points):
    if len(points) < 4:
        return ""
    P = np.asarray(points, dtype=np.float64)
    volume = abs(np.linalg.det(P[1:4] - P[0])) / 6.0
    radius = np.linalg.norm(P - P.mean(axis=0), axis=1).mean()
    if volume < 1e-2 * radius**3:
        return " Warning: the four points are nearly coplanar; spread them in 3-D."
    return ""


# ======================================================================================
# Gradio app
# ======================================================================================

def build_app(args, items, ex):
    import gradio as gr

    out = Path(args.out)
    results = {
        "version": "v2" if args.per_view else "v1",
        "mode": "per_view" if args.per_view else "per_scene",
        "n_points": args.n_points,
        "scenes": {}
    }

    if out.exists():
        with open(out, "r", encoding="utf-8") as f:
            old = json.load(f)
        results["scenes"] = old.get("scenes", {})

    pending = {}
    if args.per_view:
        for item in items:
            if item.get("cams"):
                records = load_camera_records(item["cams"])
            else:
                with open(item["pairs"], "r", encoding="utf-8") as f:
                    records = json.load(f)

            keys = [key for key, _ in gt_groups(records)]
            entry = results["scenes"].get(item["name"], {})
            done = set(entry.get("views", {})) if not args.redo else set()
            pending[item["name"]] = {key for key in keys if key not in done}

        todo = [item for item in items if pending[item["name"]]]
        skipped = [
            f"{item['name']}: {len(set(key for key, _ in gt_groups(load_camera_records(item['cams']) if item.get('cams') else json.load(open(item['pairs'], encoding='utf-8')))) - pending[item['name']])} view(s)"
            for item in items if pending[item["name"]] and len(pending[item["name"]]) >= 0
        ]
        # Report only scenes that actually have completed views.
        skipped = [
            f"{item['name']}: {len(set(key for key, _ in gt_groups(load_camera_records(item['cams']) if item.get('cams') else json.load(open(item['pairs'], encoding='utf-8')))) - pending[item['name']])} view(s)"
            for item in items
            if len(set(key for key, _ in gt_groups(load_camera_records(item['cams']) if item.get('cams') else json.load(open(item['pairs'], encoding='utf-8')))) - pending[item['name']]) > 0
        ]
    else:
        todo = [
            item for item in items
            if args.redo or item["name"] not in results["scenes"]
        ]
        skipped = [item["name"] for item in items if item not in todo]

    if skipped:
        print(
            f"Already saved in {out} and skipped: {skipped} "
            f"(use --redo to pick again, or another --out)",
            flush=True
        )

    if not todo:
        print(
            f"Nothing to do: everything is already in {out}. "
            f"Use --redo or choose another --out.",
            flush=True
        )
        return None

    app = SimpleNamespace(
        scene=None, i=-1, v=0, total=len(todo), errors=[]
    )

    def save_json():
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_suffix(out.suffix + ".tmp")
        with open(temp, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        temp.replace(out)

    def current_view(slider_value):
        return app.v if args.per_view else int(slider_value)

    def status(extra=""):
        scene = app.scene
        if scene is None:
            errors = "".join(f"\n\n:warning: {e}" for e in app.errors)
            return f"**All done.** Results are in `{out}`.{errors}\n\n{extra}"

        n = len(scene.picks)
        if args.per_view:
            where = (
                f"**Scene {app.i+1}/{app.total} `{scene.name}` — "
                f"GT view {app.v+1}/{len(scene.views)}** "
                f"(gt_idx {scene.keys[app.v]}, "
                f"used by {len(scene.view_pairs[app.v])} camera record(s))"
            )
        else:
            where = f"**Scene {app.i+1}/{app.total}: `{scene.name}`**"

        instruction = (
            "  \nClick on the object."
            if n < args.n_points
            else "  \nAll points set — press **Save & next**."
        )
        errors = "".join(f"  \n:warning: {e}" for e in app.errors)
        suffix = f"  \n{extra}" if extra else ""
        return f"{where} — points {n}/{args.n_points}" + instruction + errors + suffix

    def table():
        scene = app.scene
        if scene is None or not scene.picks:
            return "_no points yet_"

        rows = [
            "| # | view | x | y | z (PLY units) |",
            "|---|---|---:|---:|---:|"
        ]
        for k, pick in enumerate(scene.picks):
            x, y, z = pick["X"] / scene.unit
            rows.append(
                f"| {k+1} | {scene.keys[pick['view']]} | "
                f"{x:.3f} | {y:.3f} | {z:.3f} |"
            )
        return "\n".join(rows)

    def view_update():
        scene = app.scene
        if args.per_view or scene is None:
            return gr.update()
        return gr.update(
            minimum=0,
            maximum=max(len(scene.views)-1, 1),
            value=0,
            step=1
        )

    def load_next():
        app.scene, app.v = None, 0
        while True:
            app.i += 1
            if app.i >= app.total:
                return
            item = todo[app.i]
            try:
                app.scene = Scene(
                    item, args, ex, pending.get(item["name"])
                )
                return
            except Exception as exc:
                import traceback
                traceback.print_exc()
                app.errors.append(
                    f"Scene `{item['name']}` could not be loaded: "
                    f"{type(exc).__name__}: {exc}"
                )

    def advance():
        scene = app.scene
        if args.per_view and scene is not None:
            scene.picks = []
            app.v += 1
            if app.v < len(scene.views):
                return
        load_next()

    def show(slider_value, extra=""):
        scene = app.scene
        if scene is None:
            image = placeholder(
                args.res, "no scene loaded — see the status message"
            )
        else:
            image = scene.annotated(current_view(slider_value))
        return image, status(extra), table()

    def on_click(slider_value, evt: gr.SelectData):
        scene = app.scene
        if scene is None:
            return show(slider_value)

        if len(scene.picks) >= args.n_points:
            return show(
                slider_value,
                "Already have all points — undo one or save."
            )

        x, y = evt.index[0], evt.index[1]
        message = scene.add_click(current_view(slider_value), x, y)
        return show(slider_value, message)

    def on_undo(slider_value):
        if app.scene and app.scene.picks:
            app.scene.picks.pop()
        return show(slider_value)

    def on_clear(slider_value):
        if app.scene:
            app.scene.picks.clear()
        return show(slider_value)

    def on_save(slider_value):
        scene = app.scene
        if scene is None:
            return (*show(slider_value), view_update())

        if len(scene.picks) != args.n_points:
            return (
                *show(
                    slider_value,
                    f"Need exactly {args.n_points} points before saving."
                ),
                view_update()
            )

        if args.per_view:
            rec = scene.record(app.v)

            # Preserve an older per-scene entry instead of overwriting it.
            if (
                scene.name in results["scenes"]
                and "views" not in results["scenes"][scene.name]
            ):
                old_name = scene.name + "__per_scene"
                results["scenes"][old_name] = results["scenes"].pop(scene.name)

            entry = results["scenes"].setdefault(
                scene.name,
                {"unit": scene.unit, "views": {}}
            )
            entry["unit"] = scene.unit
            entry["views"][scene.keys[app.v]] = rec
        else:
            rec = scene.record()
            results["scenes"][scene.name] = rec

        save_json()
        warning = coplanar_warning(rec["points_ply"])
        advance()
        return (*show(0, "Saved." + warning), view_update())

    def on_skip(slider_value):
        advance()
        return (*show(0, "Skipped."), view_update())

    load_next()

    with gr.Blocks(title="Pick object points") as demo:
        gr.Markdown(
            "### Pick points around the object of interest\n"
            + (
                "One GT view at a time: click the required points, then "
                "**Save & next**. "
                if args.per_view
                else "Slide between GT views and click on the object surface. "
            )
            + "Points are stored as 3-D world points using rendered depth."
        )

        stat = gr.Markdown(status())
        img = gr.Image(
            value=app.scene.annotated(current_view(0)) if app.scene else None,
            type="numpy",
            interactive=False,
            label="GT view"
        )

        view = gr.Slider(
            0,
            max(len(app.scene.views)-1, 1) if app.scene else 1,
            value=0,
            step=1,
            label="GT view index",
            visible=not args.per_view
        )

        with gr.Row():
            b_undo = gr.Button("Undo last point")
            b_clear = gr.Button("Clear points")
            b_save = gr.Button("Save & next", variant="primary")
            b_skip = gr.Button("Skip")

        tab = gr.Markdown(table())
        outputs = [img, stat, tab]

        if not args.per_view:
            view.change(lambda v: show(v), view, outputs)

        img.select(on_click, view, outputs)
        b_undo.click(on_undo, view, outputs)
        b_clear.click(on_clear, view, outputs)
        b_save.click(on_save, view, outputs + [view])
        b_skip.click(on_skip, view, outputs + [view])

    return demo


# ======================================================================================
# CLI
# ======================================================================================

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--manifest", default=None,
        help="Manifest used by exp9.py: list of {name, ply, pairs[, unit]}"
    )
    parser.add_argument("--ply", default=None, help="Input PLY file")
    parser.add_argument("--pairs", default=None, help="Legacy pairs JSON")
    parser.add_argument(
        "--cams", default=None,
        help="Direct camera JSON: list of {c2w, fov_y}"
    )
    parser.add_argument("--name", default=None, help="Scene name")
    parser.add_argument(
        "--unit", type=float, default=None,
        help="Scene units per PLY unit (default: exp9.UNIT_DEFAULT)"
    )
    parser.add_argument("--out", default="object_points.json")
    parser.add_argument(
        "--n-points", type=int, default=4, dest="n_points"
    )
    parser.add_argument(
        "--res", type=int, default=672,
        help="Render/display resolution in pixels (square)"
    )
    parser.add_argument(
        "--per-scene", action="store_true", dest="per_scene",
        help="One set of points per PLY, with a GT-view slider"
    )
    parser.add_argument(
        "--max-views", type=int, default=12, dest="max_views",
        help="--per-scene only: maximum GT views in the slider"
    )
    parser.add_argument(
        "--redo", action="store_true",
        help="Redo views/scenes already saved in --out"
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Save a contact sheet of rendered GT views"
    )
    parser.add_argument(
        "--share", action="store_true",
        help="Create a Gradio public link"
    )
    parser.add_argument("--port", type=int, default=None)

    args = parser.parse_args()
    args.per_view = not args.per_scene

    if args.n_points < 1:
        parser.error("--n-points must be at least 1")
    if args.res < 1:
        parser.error("--res must be positive")
    if args.max_views < 1:
        parser.error("--max-views must be at least 1")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import exp9 as ex

    if args.unit is None:
        args.unit = ex.UNIT_DEFAULT

    try:
        items = load_items(args, ex)
    except Exception as exc:
        parser.error(str(exc))

    demo = build_app(args, items, ex)
    if demo is None:
        return

    demo.launch(share=args.share, server_port=args.port)
    print(f"JSON: {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
