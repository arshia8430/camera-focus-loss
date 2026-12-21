"""exp9_human.py -- experiment 9 with ONE test loss built from human similarity ratings (human_eye.csv).

Same pipeline as exp9.py (same scenes / pairs, Adam + cosine schedule, 9 camera parameters, per-step GIFs with DINO / NSO /
DCRE, learning-rate tuning, summary plots): everything is imported from exp9.py. Only the loss is different.

------------------------------------------------------------------------------------------------------------------------
The idea
------------------------------------------------------------------------------------------------------------------------
human_eye.csv: a person compared a render from the GT camera with a render from a perturbed camera and gave a rating
1 (looks the same) ... 4 (very different); lower = more similar. Every row is one perturbation of the GT camera:
a relative rotation (dq), a relative focal length (f_pct) and a relative translation (tx,ty,tz in cm, GT camera axes).

A camera c is described *relative to its GT camera* by a point in a 7-D "perceptual space":

        v(c) = [ r_x r_y r_z | phi | tau_x tau_y tau_z ]

        r   = rotation vector (rad) of  R_gt^T R_c                 (relative rotation, GT camera axes)
        phi = ln(f_c / f_gt)                                        (relative focal length = FOV change; ratio)
        tau = (R_gt^T (t_c - t_gt)) / f_c                           (translation in the GT axes, divided by the focal length;
                                                                     translation in cm: scene units * --cm-per-unit,
                                                                     f_c in the pixel units of the human test: f_ref * f_c / f_gt)

Everything is relative / dimensionless: the GT camera is the origin (v = 0 <=> identical image), and the scale of the
scene and the resolution drop out. Dividing the translation by the focal length puts it on the same numerical scale as an
angle in radians and a focal ratio (the fit of the ratings in this space has nearly equal slope on the three groups --
printed at start-up), so plain Euclidean distance in this space is a meaningful "perceptual distance".

At every optimisation step, for every camera:
    1. embed the current camera:                 v = v(c)
    2. estimate its human grade g_hat(v)         (distance-weighted k nearest rated cameras of the CSV)  -> grade g = round(g_hat)
    3. find the nearest camera of the space with a LOWER score (rating <= g-1; the GT is a camera with score 0, so for g = 1
       the target is the GT, v* = 0). Only the score matters: the target may be anywhere, it need not be closer to the GT.
    4. loss = MSE(v, v*)   (v* is a constant target; the gradient moves the camera towards it)
so the camera hops through the rated cameras 4 -> 3 -> 2 -> 1 -> GT, each hop being the nearest perceptual improvement.

Usage (same arguments as exp9.py):
    python exp9_human.py --ply scene.ply --pairs pairs_selected.json --name scene1 --human-csv human_eye.csv
Results: results/exp9_human/<scene>/*.gif, exp9_metrics.csv, exp9_lr_tuning.csv, exp9_summary.csv
Extra columns for comparison: --compare "Hard(zf=1);Soft(zf=1,s=4)"  (any exp9 loss, reference points as in --modes)
"""
import numpy as np
import pandas as pd
import torch

import exp9
from config import dev, set_results_dir
from exp9 import build_runs, idx_cams

V_SCALE = 0.1                 # the loss is the MSE in units of 0.1 (a constant factor; Adam does not care, plots are nicer)
GRADE_MAX = 4


# ======================================================================================
# Dataset -> perceptual space (numpy)
# ======================================================================================
def dataset_coords(d):
    """(N,7) coordinates [r(3), phi, tau(3)] of every row of human_eye.csv, and the reference focal length f_ref (px)."""
    q = d[["dq_w", "dq_x", "dq_y", "dq_z"]].to_numpy(float)
    q = q * np.where(q[:, :1] < 0, -1.0, 1.0)                                  # q and -q are the same rotation: w >= 0
    n = np.linalg.norm(q[:, 1:], axis=1, keepdims=True)
    rv = q[:, 1:] / np.maximum(n, 1e-12) * (2 * np.arctan2(n, q[:, :1]))       # axis * angle (rad)
    phi = np.log1p(d["f_pct"].to_numpy(float) / 100.0)                         # ln(f / f_gt)
    f_ref = float(np.median(d["f_px"] / (1 + d["f_pct"] / 100.0)))             # focal length of the unperturbed test camera
    tau = d[["tx_cm", "ty_cm", "tz_cm"]].to_numpy(float) / d["f_px"].to_numpy(float)[:, None]
    return np.concatenate([rv, phi[:, None], tau], 1), f_ref


def sensitivity(V, s):
    """Least-squares slope of the rating per unit of |rotation|, |phi|, |translation / f| (is the space isotropic?)."""
    X = np.c_[np.ones(len(V)), np.linalg.norm(V[:, :3], axis=1), np.abs(V[:, 3]), np.linalg.norm(V[:, 4:], axis=1)]
    b, *_ = np.linalg.lstsq(X, s, rcond=None)
    return b[1:], 1 - ((s - X @ b) ** 2).sum() / ((s - s.mean()) ** 2).sum()


# ======================================================================================
# Differentiable embedding of a camera
# ======================================================================================
def rotvec(R):
    """Rotation vector (B,3) of rotation matrices (B,3,3): the inverse of exp (axis_angle_to_matrix)."""
    w = 0.5 * torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)   # sin(th) * axis
    s = torch.sqrt((w * w).sum(1) + 1e-24)
    c = 0.5 * (R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1)                                                   # cos(th)
    return w * (torch.atan2(s, c) / s)[:, None]


def embed_cam(cam, gt, cm_per_unit, f_ref):
    """(B,7) perceptual coordinates of the cameras `cam` relative to their GT cameras `gt` (differentiable)."""
    Rg = gt["R"]
    r = rotvec(Rg.transpose(1, 2) @ cam["R"])
    phi = torch.log(cam["K"][:, 1, 1] / gt["K"][:, 1, 1])
    t_cm = (Rg.transpose(1, 2) @ (cam["t"] - gt["t"]).unsqueeze(-1)).squeeze(-1) * cm_per_unit
    tau = t_cm / (f_ref * torch.exp(phi))[:, None]                             # divided by the focal length (human-test pixels)
    return torch.cat([r, phi[:, None], tau], 1)


# ======================================================================================
# The perceptual space and the loss
# ======================================================================================
class HumanSpace:
    def __init__(self, csv, cm_per_unit=100.0, k=7, w_rot=1.0, w_fov=1.0, w_trans=1.0, keep_null=False):
        d = pd.read_csv(csv)
        need = {"dq_w", "dq_x", "dq_y", "dq_z", "f_pct", "f_px", "tx_cm", "ty_cm", "tz_cm", "rating"}
        assert need <= set(d.columns), f"{csv}: missing columns {sorted(need - set(d.columns))}"
        self.df = d
        V, self.f_ref = dataset_coords(d)
        s = d["rating"].to_numpy(float)
        null = (np.abs(V).max(1) < 1e-12)                                      # zero perturbation = the identical image
        self.n_null = int(null.sum())
        self.s_raw = s.copy()
        if not keep_null:
            s[null] = 1.0                                                      # a rating > 1 there is human noise, not a property of the image
        self.V_np, self.s_np = V, s
        self.cm_per_unit, self.k, self.keep_null = float(cm_per_unit), int(k), keep_null
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
        self.W = T([w_rot] * 3 + [w_fov] + [w_trans] * 3)
        zero = np.zeros((1, 7))
        self.Ve = T(np.vstack([V, zero])) * self.W                              # grade estimation: CSV + the GT itself (grade 1)
        self.se = T(np.r_[s, 1.0])
        self.Vt = T(np.vstack([V, zero])) * self.W                              # target search: CSV + the GT itself (grade 0 = best)
        self.st = T(np.r_[s, 0.0])

    # ---------------- estimation / target selection (no gradient) ----------------
    @torch.no_grad()
    def grade(self, v):
        """Distance-weighted kNN estimate of the human rating of cameras with coordinates v (B,7) -> (B,)"""
        dd = torch.cdist(v * self.W, self.Ve)
        dk, ik = dd.topk(min(self.k, dd.shape[1]), largest=False)
        w = torch.exp(-2.0 * (dk / dk[:, -1:].clamp_min(1e-6)) ** 2)
        return (w * self.se[ik]).sum(1) / w.sum(1)

    @torch.no_grad()
    def target(self, v):
        """v (B,7) -> target coordinates (B,7) and diagnostics: grade estimate, target rating, |v|, distance to the target."""
        vw = v * self.W
        gh = self.grade(v)
        g = torch.floor(gh + 0.5).clamp(1, GRADE_MAX)                          # current grade (1..4)
        dd = torch.cdist(vw, self.Vt)
        ok = self.st[None, :] <= (g[:, None] - 1)                              # lower score (the GT, score 0, always qualifies)
        idx = dd.masked_fill(~ok, float("inf")).argmin(1)                      # nearest of them, wherever it is
        tgt = self.Vt[idx] / self.W
        return tgt, dict(grade=gh, target_rating=self.st[idx], norm=vw.norm(dim=1), dist=dd.gather(1, idx[:, None])[:, 0])

    # ---------------- the loss ----------------
    def loss(self, cam, gt):
        v = embed_cam(cam, gt, self.cm_per_unit, self.f_ref)
        tgt, _ = self.target(v.detach())
        return (((v - tgt) * self.W / V_SCALE) ** 2).mean(1)                   # MSE to the (constant) target, per camera

    def describe(self):
        d = self.df
        b, r2 = sensitivity(self.V_np, self.s_np)
        print(f"human_eye: {len(d)} ratings (1 = same ... 4 = very different): "
              + ", ".join(f"{g}: {int((self.s_raw == g).sum())}" for g in range(1, GRADE_MAX + 1))
              + f" | {self.n_null} null trials (zero perturbation)" + ("" if self.n_null == 0 else
              f", raw ratings {sorted(self.s_raw[np.abs(self.V_np).max(1) < 1e-12].astype(int).tolist())}"
              + (" kept" if self.keep_null else " -> set to 1")))
        V = self.V_np
        print(f"space v = [rotation (rad) | ln f-ratio | translation(cm)/f]:  max |rot| {np.linalg.norm(V[:, :3], axis=1).max():.3f}, "
              f"max |phi| {np.abs(V[:, 3]).max():.3f}, max |t/f| {np.linalg.norm(V[:, 4:], axis=1).max():.3f}   (f_ref = {self.f_ref:.1f} px)")
        print(f"rating slope per unit  rot {b[0]:.1f}  |  fov {b[1]:.1f}  |  t/f {b[2]:.1f}   (R2 {r2:.2f}); "
              f"similar slopes = the three groups are on a comparable perceptual scale (one grade ~ {1 / b.mean():.3f} units)")


# ======================================================================================
# Hooks for exp9.run
# ======================================================================================
def make_runs_fn(space, args):
    lr0 = float(args.lr or 0.05)

    def make(args_, gt, cam0, pix_gt, pts_gt, modes):
        runs = [dict(key="HumanEye", base="HumanEye", mode="-", fn=lambda c, t, x=None: space.loss(c, t), lr=lr0, world=None,
                     space=space, label_fn=lambda lr: f"HumanEye(k={space.k}) lr {lr:g}")]
        names = [n for n in (args.compare or "").split(";") if n]
        if names:
            runs += build_runs(names, {n: lr0 for n in names}, modes, gt, pix_gt, pts_gt)
        return runs
    return make


def extra_fn(runs, snaps, gt, b):
    """GIF line of the HumanEye column: estimated grade -> target grade, distance of the camera to the GT in the space."""
    out = {}
    for r in runs:
        sp = r.get("space")
        if sp is None:
            continue
        S = snaps[r["key"]]
        nF = S["t"].shape[0]
        cam = {k: S[k][:, b] for k in ("K", "R", "t")}
        g1 = idx_cams(gt, [b])
        gtn = {k: v.expand(nF, *v.shape[1:]).contiguous() for k, v in g1.items()}
        v = embed_cam(cam, gtn, sp.cm_per_unit, sp.f_ref).detach()
        _, dg = sp.target(v)
        gh, tr, nv = (dg[k].cpu().numpy() for k in ("grade", "target_rating", "norm"))
        out[r["key"]] = [f"grade {gh[k]:.1f} -> {int(tr[k])} | d_GT {nv[k]:.3f}" for k in range(nF)]
    return out


def main():
    ap = exp9.make_parser(__doc__)
    ap.add_argument("--human-csv", default="human_eye.csv", dest="human_csv", help="human rating table")
    ap.add_argument("--cm-per-unit", type=float, default=100.0, dest="cm_per_unit",
                    help="centimetres per scene unit (default 100: the scene units are metres, see --unit)")
    ap.add_argument("--knn", type=int, default=7, help="neighbours used to estimate the grade of a camera")
    ap.add_argument("--w-rot", type=float, default=1.0, dest="w_rot", help="axis weight of the rotation coordinates")
    ap.add_argument("--w-fov", type=float, default=1.0, dest="w_fov", help="axis weight of the focal-length coordinate")
    ap.add_argument("--w-trans", type=float, default=1.0, dest="w_trans", help="axis weight of the translation / f coordinates")
    ap.add_argument("--keep-null-ratings", action="store_true", dest="keep_null",
                    help="keep the human ratings of the zero-perturbation trials (default: they are set to 1)")
    ap.add_argument("--compare", default=None, help="';'-separated exp9 losses added as extra GIF columns, e.g. 'Hard(zf=1);P-MSE'")
    ap.add_argument("--describe-only", action="store_true", dest="describe_only", help="print the dataset / space summary and exit")
    ap.set_defaults(modes="corner")
    args = ap.parse_args()
    assert args.metric_every % exp9.SNAP_EVERY == 0, f"--metric-every must be a multiple of {exp9.SNAP_EVERY}"
    exp9.RENDER_BS = args.render_bs
    if args.out:
        set_results_dir(args.out)
    space = HumanSpace(args.human_csv, args.cm_per_unit, args.knn, args.w_rot, args.w_fov, args.w_trans, args.keep_null)
    space.describe()
    if args.describe_only:
        return
    tag = "exp9_human"
    if args.stage in ("run", "all"):
        exp9.run(args, make_runs=make_runs_fn(space, args), extra_fn=extra_fn, tag=tag)
    if args.stage in ("analyze", "all"):
        exp9.analyze(args, tag=tag)


if __name__ == "__main__":
    main()