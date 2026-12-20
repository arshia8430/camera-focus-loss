"""Shared view helpers for the procedural and HSSD mesh adapters."""

import hashlib
import math
from pathlib import Path


def mesh_source_identity(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:20]


def overflow_safe_bin_capacity(face_count):
    """A near-plane-clipped triangle can generate at most two triangles."""
    if face_count <= 0:
        raise ValueError("A mesh must have at least one face")
    return max(10000, 2 * int(face_count))


def resize_view_tensor(tensor, size, mode):
    import torch.nn.functional as F

    if tensor.shape[-2:] == (size, size):
        return tensor
    if mode == "bilinear":
        return F.interpolate(tensor, size=(size, size), mode=mode, align_corners=False, antialias=True)
    if mode == "nearest-exact":
        return F.interpolate(tensor.float(), size=(size, size), mode=mode).to(tensor.dtype)
    raise ValueError(f"Unknown interpolation mode {mode!r}")


def render_soft_rgb(mesh, cam, size, to_p3d, hard_renderer):
    """Render a softly blended view with the same lighting and camera as evaluation."""
    import torch
    from dataclasses import replace
    from pytorch3d.renderer import BlendParams, MeshRasterizer, SoftPhongShader

    device = cam["t"].device
    sigma = 1e-4
    settings = replace(hard_renderer.rasterizer.raster_settings, faces_per_pixel=8,
                       blur_radius=math.log(1 / 1e-4 - 1) * sigma)
    rasterizer = MeshRasterizer(raster_settings=settings)
    lighting = hard_renderer.shader
    shader = SoftPhongShader(device=device, lights=lighting.lights, materials=lighting.materials,
                             blend_params=BlendParams(sigma=sigma, gamma=sigma, background_color=(0.5,) * 3))
    # One mesh at a time bounds GPU memory for large HSSD scenes.
    rgb = []
    for i in range(len(cam["t"])):
        cameras = to_p3d({k: v[i:i + 1] for k, v in cam.items()})
        fragments = rasterizer(mesh, cameras=cameras)
        rgba = shader(fragments, mesh, cameras=cameras)
        rgb.append(rgba[..., :3].permute(0, 3, 1, 2))
    return resize_view_tensor(torch.cat(rgb), size, "bilinear").clamp(0, 1)
