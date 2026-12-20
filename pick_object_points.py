"""pick_object_points.py - choose 4 world-space points around an object of interest, scene by scene.

Put this file next to exp9.py (it re-uses its PLY loader, renderer and manifest format) and run

    python pick_object_points.py --manifest manifest.json --out object_points.json
    python pick_object_points.py --ply scene.ply --pairs pairs.json --name livingroom      # one scene

For every scene the GT cameras of pairs.json are rendered and shown in a browser tab (Gradio; in Colab it
appears inline, add --share for a public link). Use the slider to move between GT views and CLICK on the
surface of the object: each click is un-projected with the rendered depth to a 3-D point in the PLY frame.
The 4 points can be clicked in different views; every picked point is drawn in all views (with the 6 edges
once all 4 exist) so you can check that they really enclose the object. "Save & next scene" appends the
scene to the JSON and loads the next one. Scenes already in the JSON are skipped (use --redo to redo them).

Output (JSON):
    {"version": "v1", "n_points": 4,
     "scenes": {"<name>": {"unit": 0.45,
                           "points_ply":   [[x, y, z] x4],    # PLY frame (what gsplat renders with)
                           "points_scene": [[x, y, z] x4],    # = points_ply * unit (normalised frame of the cameras / losses)
                           "center_ply": [...], "radius_ply": r,
                           "picks": [{"pair": k, "pixel": [u, v], "depth_scene": d}, ...]}}}
"""
import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240)]


# ======================================================================================
# Pure-numpy camera geometry (cameras live in the normalised frame: t in scene units, R = cam->world)
# ======================================================================================
def to_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def unproject(K, R, t, u, v, depth):
    """Pixel (u, v) in the IMG x IMG frame + z-depth -> world point (scene units)."""
    q = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    return t + depth * (R @ q)


def project(K, R, t, X):
    """World point -> (u, v, z) in the IMG x IMG frame."""
    Xc = R.T @ (X - t)
    z = Xc[2]
    return K[0, 0] * Xc[0] / z + K[0, 2], K[1, 1] * Xc[1] / z + K[1, 2], z


def sample_depth(D, x, y, r=2):
    """Median of the non-zero depths in a small window (0 = no surface there)."""
    p = D[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
    p = p[p > 0]
    return float(np.median(p)) if p.size else 0.0


# ======================================================================================
# Scene loading (exp9 is imported lazily so that the geometry above can be tested without a GPU)
# ======================================================================================
class Scene:
    def __init__(self, item, args, ex):
        self.name = item["name"]
        self.unit = float(item.get("unit", args.unit))
        pairs = json.load(open(item["pairs"]))
        # unique GT views (several pairs may share one GT camera), then at most --max-views of them
        seen, views = set(), []
        for i, p in enumerate(pairs):
            key = tuple(np.round(np.asarray(p["gt"]["c2w"], np.float64).ravel(), 5)) + (round(float(p["gt"]["fov_y"]), 5),)
            if key not in seen:
                seen.add(key)
                views.append(i)
        if len(views) > args.max_views:
            views = [views[int(round(k))] for k in np.linspace(0, len(views) - 1, args.max_views)]
        self.views = views                                           # original pair indices
        poses = [pairs[i]["gt"] for i in views]
        print(f"[{self.name}] loading {item['ply']} ...", flush=True)
        G = ex.load_gaussians(item["ply"])
        cams = ex.cams_from_poses(poses, self.unit)
        self.K, self.R, self.t = (to_np(cams[k]).astype(np.float64) for k in ("K", "R", "t"))
        self.res, self.s = args.res, args.res / ex.IMG
        rgb, dep = [], []
        for i in range(0, len(views), 4):                            # render in small chunks, keep results on the CPU
            c = {k: v[i:i + 4] for k, v in cams.items()}
            im, d = ex.render(G, c, self.unit, res=self.res, depth=True)
            im = to_np(im)
            if not np.isfinite(im).all():
                print(f"  WARNING: {(~np.isfinite(im)).sum()} non-finite colour values in views {i}..{i + 3} (set to grey)", flush=True)
                im = np.nan_to_num(im, nan=0.5, posinf=1.0, neginf=0.0)
            rgb.append((im.transpose(0, 2, 3, 1) * 255).clip(0, 255).astype(np.uint8))
            dep.append(to_np(d).astype(np.float32))
        self.rgb, self.depth = np.concatenate(rgb), np.concatenate(dep)
        for k in range(len(views)):                                  # per-view diagnostics (black views are easy to spot here)
            print(f"  view {k} (pair {views[k]}): cam at {np.round(self.t[k] / self.unit, 2).tolist()} (PLY units), "
                  f"fov_y={math.degrees(2 * math.atan(0.5 * ex.IMG / self.K[k, 0, 0])):.1f} deg, "
                  f"mean rgb={self.rgb[k].mean():.0f}/255, surface hit={100 * (self.depth[k] > 0).mean():.0f}%", flush=True)
        if args.debug:
            n = len(views)
            sheet = np.concatenate([np.concatenate(list(self.rgb[r:r + 4]) + [np.zeros_like(self.rgb[0])] * (4 - len(self.rgb[r:r + 4])), 1)
                                    for r in range(0, n, 4)], 0)
            Image.fromarray(sheet).resize((sheet.shape[1] // 3, sheet.shape[0] // 3)).save(f"debug_{self.name}.png")
            print(f"  saved debug_{self.name}.png (contact sheet of all GT views)", flush=True)
        del G
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        self.picks = []                                              # dicts: view (index in self.views), pixel, depth, X (scene units)

    # ---------------------------------------------------------------------------------
    def add_click(self, v, x, y):
        x, y = int(np.clip(x, 0, self.res - 1)), int(np.clip(y, 0, self.res - 1))
        d = sample_depth(self.depth[v], x, y)
        if d <= 0:
            return "No surface under that pixel (grey background) - click on the object itself."
        u_img, v_img = (x + 0.5) / self.s, (y + 0.5) / self.s       # continuous pixel coordinates in the IMG frame
        X = unproject(self.K[v], self.R[v], self.t[v], u_img, v_img, d)
        self.picks.append(dict(view=v, pixel=[u_img, v_img], depth=d, X=X))
        return ""

    def annotated(self, v):
        im = Image.fromarray(self.rgb[v].copy())
        dr = ImageDraw.Draw(im)
        uv = []
        for p in self.picks:
            u, w, z = project(self.K[v], self.R[v], self.t[v], p["X"])
            uv.append((u * self.s - 0.5, w * self.s - 0.5) if z > 1e-3 else None)
        if len(self.picks) >= 4:
            for a in range(len(uv)):
                for b in range(a + 1, len(uv)):
                    if uv[a] and uv[b]:
                        dr.line([uv[a], uv[b]], fill=(255, 255, 255), width=1)
        for i, q in enumerate(uv):
            if q is None:
                continue
            r = max(5, self.res // 90)
            dr.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=COLORS[i % len(COLORS)], outline=(255, 255, 255), width=2)
            dr.text((q[0] + r + 2, q[1] - r - 2), str(i + 1), fill=(255, 255, 255))
        return np.asarray(im)

    def record(self):
        X = np.stack([p["X"] for p in self.picks])                   # scene units
        P = X / self.unit
        c = P.mean(0)
        return dict(unit=self.unit, points_ply=P.tolist(), points_scene=X.tolist(), center_ply=c.tolist(),
                    radius_ply=float(np.linalg.norm(P - c, axis=1).mean()),
                    picks=[dict(pair=self.views[p["view"]], pixel=[float(a) for a in p["pixel"]],
                                depth_scene=p["depth"]) for p in self.picks])


def placeholder(res, text):
    im = Image.new("RGB", (res, res), (200, 200, 200))
    ImageDraw.Draw(im).text((res // 20, res // 2), text, fill=(0, 0, 0))
    return np.asarray(im)


def coplanar_warning(P):
    if len(P) < 4:
        return ""
    P = np.asarray(P)
    vol = abs(np.linalg.det(P[1:4] - P[0])) / 6.0
    r = np.linalg.norm(P - P.mean(0), axis=1).mean()
    return " Warning: the 4 points are almost coplanar - spread them in 3-D." if vol < 1e-2 * r ** 3 else ""


# ======================================================================================
# Gradio app
# ======================================================================================
def build_app(args, items, ex):
    import gradio as gr

    out = Path(args.out)
    results = {"version": "v1", "n_points": args.n_points, "scenes": {}}
    if out.exists():
        old = json.load(open(out))
        results["scenes"] = old.get("scenes", {})
    todo = [it for it in items if args.redo or it["name"] not in results["scenes"]]
    skipped = [it["name"] for it in items if it not in todo]
    if skipped:
        print(f"Skipping scene(s) already saved in {out}: {skipped}  (use --redo to pick them again, or another --out)", flush=True)
    if not todo:
        print(f"Nothing to do: every scene is already in {out}. Use --redo to pick again, or give a new --out.", flush=True)
        return None
    app = SimpleNamespace(scene=None, i=-1, total=len(todo), errors=[])          # single-user tool: plain module-level state

    def save_json():
        json.dump(results, open(out, "w"), indent=1)

    def status(extra=""):
        s = app.scene
        if s is None:
            errs = "".join(f"\n\n:warning: {e}" for e in app.errors)
            return f"**No more scenes.** {len(results['scenes'])} scene(s) saved to `{out}`.{errs}\n\n{extra}"
        n = len(s.picks)
        head = f"**Scene {app.i + 1}/{app.total}: `{s.name}`** - points {n}/{args.n_points}"
        todo_txt = "  \nClick on the object (any GT view)." if n < args.n_points else "  \nAll points set - press *Save & next scene*."
        errs = "".join(f"  \n:warning: {e}" for e in app.errors)
        return head + todo_txt + errs + (f"  \n{extra}" if extra else "")

    def table():
        s = app.scene
        if s is None or not s.picks:
            return "_no points yet_"
        rows = ["| # | view | x | y | z (PLY units) |", "|---|---|---|---|---|"]
        for k, p in enumerate(s.picks):
            x, y, z = p["X"] / s.unit
            rows.append(f"| {k + 1} | {s.views[p['view']]} | {x:.3f} | {y:.3f} | {z:.3f} |")
        return "\n".join(rows)

    def view_update():
        s = app.scene
        return gr.update(minimum=0, maximum=max(len(s.views) - 1, 1), value=0, step=1) if s else gr.update()

    def load_next():
        """Load the next scene; a scene that fails to load is reported (console + status) and skipped, never silently."""
        app.scene = None
        while True:
            app.i += 1
            if app.i >= app.total:
                return
            try:
                app.scene = Scene(todo[app.i], args, ex)
                return
            except Exception as e:
                import traceback
                traceback.print_exc()
                app.errors.append(f"Scene `{todo[app.i]['name']}` could not be loaded: {type(e).__name__}: {e}")

    def show(v, extra=""):
        s = app.scene
        img = s.annotated(int(v)) if s else placeholder(args.res, "no scene loaded - see the message above")
        return img, status(extra), table()

    def on_click(v, evt: gr.SelectData):
        s = app.scene
        if s is None:
            return show(v)
        if len(s.picks) >= args.n_points:
            return show(v, "Already have all points - undo one or save.")
        x, y = evt.index[0], evt.index[1]
        return show(v, s.add_click(int(v), x, y))

    def on_undo(v):
        if app.scene and app.scene.picks:
            app.scene.picks.pop()
        return show(v)

    def on_clear(v):
        if app.scene:
            app.scene.picks.clear()
        return show(v)

    def on_save(v):
        s = app.scene
        if s is None:
            return (*show(v), view_update())
        if len(s.picks) != args.n_points:
            return (*show(v, f"Need exactly {args.n_points} points before saving."), view_update())
        rec = s.record()
        results["scenes"][s.name] = rec
        save_json()
        warn = coplanar_warning(rec["points_ply"])
        load_next()
        return (*show(0, ("Saved." + warn)), view_update())

    def on_skip(v):
        load_next()
        return (*show(0, "Skipped."), view_update())

    load_next()
    with gr.Blocks(title="Pick object points") as demo:
        gr.Markdown("### Pick 4 points around the object of interest\nSlide between GT views, click on the object surface. "
                    "Points are stored as 3-D world points (un-projected with the rendered depth).")
        stat = gr.Markdown(status())
        img = gr.Image(value=app.scene.annotated(0) if app.scene else None, type="numpy", interactive=False, label="GT view")
        view = gr.Slider(0, max(len(app.scene.views) - 1, 1) if app.scene else 1, value=0, step=1, label="GT view index")
        with gr.Row():
            b_undo, b_clear = gr.Button("Undo last point"), gr.Button("Clear points")
            b_save, b_skip = gr.Button("Save & next scene", variant="primary"), gr.Button("Skip scene")
        tab = gr.Markdown(table())
        outs = [img, stat, tab]
        view.change(lambda v: show(v), view, outs)
        img.select(on_click, view, outs)
        b_undo.click(on_undo, view, outs)
        b_clear.click(on_clear, view, outs)
        b_save.click(on_save, view, outs + [view])
        b_skip.click(on_skip, view, outs + [view])
    return demo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=None, help="same manifest as exp9.py: JSON list of {name, ply, pairs[, unit]}")
    ap.add_argument("--ply", default=None)
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--unit", type=float, default=None, help="scene units per PLY unit (default: exp9.UNIT_DEFAULT = 0.45)")
    ap.add_argument("--out", default="object_points.json")
    ap.add_argument("--n-points", type=int, default=4, dest="n_points")
    ap.add_argument("--res", type=int, default=672, help="render / display resolution in pixels (square)")
    ap.add_argument("--max-views", type=int, default=12, dest="max_views", help="max GT views per scene shown in the slider")
    ap.add_argument("--debug", action="store_true", help="save debug_<scene>.png, a contact sheet of all rendered GT views")
    ap.add_argument("--redo", action="store_true", help="also redo scenes that are already in --out")
    ap.add_argument("--share", action="store_true", help="Gradio public link (e.g. Colab / remote machine)")
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import exp9 as ex
    if args.unit is None:
        args.unit = ex.UNIT_DEFAULT
    items = ex.load_manifest(args)
    demo = build_app(args, items, ex)
    if demo is None:
        return
    demo.launch(share=args.share, server_port=args.port)
    print(f"JSON: {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()