"""Coarse proxy world used by exp8 to PROPOSE scenario cameras cheaply.

The scene mesh (stage + every object instance placed by HSSD's scene_instance.json) is turned into a voxel occupancy
grid. On this grid a coarse depth map (default 24 x 24) of any camera is obtained by ray marching, and a coarse
version of NSO (Rau et al.) between two cameras is computed from two such depth maps.

The proxy is only used to *rank* random proposals (and to rank the GT cameras by how well a scenario can be built
around them). Whether a camera belongs to a scenario is always decided by the rendered NSO in exp8.py (ACCEPT), so an
inaccurate proxy can make the search slower but never make a scenario wrong.

Only torch is needed (no pytorch3d). Camera dicts follow utils.py: K (B,3,3), R (B,3,3) cam->world, t (B,3).
"""
import math

import torch
import torch.nn.functional as F


class ProxyWorld:
    def __init__(self, pts, unit, img, vox_m=0.10, max_dim=320, dilate=1):
        """pts (N,3) surface points of the scene in scene units; unit = scene units per metre; img = image side
        (pixels) of the cameras' K. vox_m = voxel size in metres; dilate closes the small gaps between samples."""
        dev = pts.device
        self.img = float(img)
        vs = float(vox_m) * float(unit)
        qs = torch.quantile(pts, torch.tensor([0.0005, 0.9995], device=dev), dim=0)       # robust to flying outliers
        lo, hi = qs[0] - 2 * vs, qs[1] + 2 * vs
        if float((hi - lo).max()) / vs > max_dim:                                         # cap the grid size
            vs = float((hi - lo).max()) / max_dim
        dims = torch.ceil((hi - lo) / vs).long().clamp_min(1)
        idx = torch.floor((pts - lo) / vs).long()
        idx = idx[((idx >= 0) & (idx < dims)).all(1)]
        occ = torch.zeros(tuple(int(d) for d in dims), dtype=torch.bool, device=dev)
        occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        if dilate > 0:
            k = 2 * dilate + 1
            occ = F.max_pool3d(occ[None, None].float(), k, 1, dilate)[0, 0] > 0
        self.occ, self.lo, self.vs, self.dims = occ, lo, vs, dims
        self.extent = float((dims.float() * vs).norm())                                   # grid diagonal

    # ----------------------------------------------------------------------------------
    def occupied(self, X):
        """X (...,3) world points -> bool (...): inside an occupied voxel (outside the grid = free)."""
        g = torch.floor((X - self.lo) / self.vs).long()
        inb = ((g >= 0) & (g < self.dims)).all(-1)
        g = torch.minimum(g.clamp_min(0), self.dims - 1)
        return self.occ[g[..., 0], g[..., 1], g[..., 2]] & inb

    def _pix(self, res, dev):
        """Pixel centres (u = column, v = row) of a res x res grid, in the pixel units of the full image; flattened
        row-major (p = row * res + col)."""
        c = (torch.arange(res, device=dev, dtype=torch.float32) + 0.5) * (self.img / res)
        v, u = torch.meshgrid(c, c, indexing="ij")
        return u.flatten(), v.flatten()

    # ----------------------------------------------------------------------------------
    @torch.no_grad()
    def depth(self, cam, res=24, max_range=None, budget=8e6):
        """Coarse z-depth maps (B,res,res) by ray marching through the grid; 0 where nothing is hit within
        max_range (scene units, default: the grid diagonal). The first occupied voxel on a ray is the hit, so the
        depth is biased towards the camera by up to ~1 voxel (the same for every camera)."""
        R, t, K = cam["R"], cam["t"], cam["K"]
        B, dev = R.shape[0], R.device
        u, v = self._pix(res, dev)
        x = (u[None] - K[:, 0, 2, None]) / K[:, 0, 0, None]
        y = (v[None] - K[:, 1, 2, None]) / K[:, 1, 1, None]
        d_cam = torch.stack([x, y, torch.ones_like(x)], -1)                               # (B,P,3), z = 1
        d_w = d_cam @ R.transpose(1, 2)                                                   # R @ d_cam
        far = self.extent if max_range is None else min(self.extent, float(max_range))
        dt = 0.35 * self.vs / float(d_cam.norm(dim=-1).max())                             # step <= 0.35 voxel along any ray
        S = int(math.ceil(far / dt))
        tg = (torch.arange(S, device=dev, dtype=torch.float32) + 0.5) * dt                # z-depth of the samples
        P = res * res
        bs = max(1, int(budget // (P * S)))
        out = []
        for i in range(0, B, bs):
            sl = slice(i, i + bs)
            X = t[sl][:, None, None, :] + tg[None, None, :, None] * d_w[sl][:, :, None, :]   # (b,P,S,3)
            hit = self.occupied(X)                                                        # (b,P,S)
            first = hit.float().argmax(-1)                                                # first occupied sample
            out.append((tg[first] * hit.any(-1)).reshape(-1, res, res))
        return torch.cat(out)

    def _unproject(self, cam, D, res):
        K, R, t = cam["K"], cam["R"], cam["t"]
        u, v = self._pix(res, D.device)
        d = D.flatten(1)
        x = (u[None] - K[:, 0, 2, None]) / K[:, 0, 0, None] * d
        y = (v[None] - K[:, 1, 2, None]) / K[:, 1, 1, None] * d
        return t[:, None] + torch.stack([x, y, d], -1) @ R.transpose(1, 2)

    @torch.no_grad()
    def nso(self, ca, Da, cb, Db, res=24, tau=0.03):
        """Coarse NSO(a -> b) (B,): fraction of the pixels of a (with depth) whose 3D point is visible in b. Same rule
        as exp8.nso_dir (nearest cell and its 4 neighbours), on the coarse depth maps, with the depth tolerance
        max(tau * depth, 2 voxels) because the coarse depths are only accurate to about a voxel."""
        va = Da.flatten(1) > 0
        X = self._unproject(ca, Da, res)
        Kb, Rb, tb = cb["K"], cb["R"], cb["t"]
        pc = (X - tb[:, None]) @ Rb                                                       # R^T (X - t)
        z = pc[..., 2]
        zc = z.clamp_min(1e-6)
        u = Kb[:, 0, 0, None] * pc[..., 0] / zc + Kb[:, 0, 2, None]
        v = Kb[:, 1, 1, None] * pc[..., 1] / zc + Kb[:, 1, 2, None]
        cell = self.img / res
        gi, gj = torch.floor(u / cell).long(), torch.floor(v / cell).long()               # column, row of the coarse cell
        Dbf = Db.flatten(1)
        vis = torch.zeros_like(va)
        for du, dv in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            ii, jj = gi + du, gj + dv
            inside = (ii >= 0) & (ii < res) & (jj >= 0) & (jj < res)
            d = Dbf.gather(1, jj.clamp(0, res - 1) * res + ii.clamp(0, res - 1))
            tol = torch.clamp(tau * d, min=2 * self.vs)
            vis |= inside & (d > 0) & ((z - d).abs() <= tol)
        vis &= va & (z > 0) & (u >= 0) & (u < self.img) & (v >= 0) & (v < self.img)
        return vis.float().sum(1) / va.float().sum(1).clamp_min(1)

    @staticmethod
    def view_stats(D, unit, min_near):
        """(hit fraction, fraction closer than min_near metres, median depth) of coarse depth maps (B,res,res)."""
        hit = D > 0
        zi = torch.where(hit, D, torch.full_like(D, 1e9))
        near = (zi < min_near * unit).float().mean((1, 2))
        return hit.float().mean((1, 2)), near, zi.flatten(1).median(1).values