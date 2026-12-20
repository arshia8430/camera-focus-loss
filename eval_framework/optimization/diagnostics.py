"""Finite-difference diagnostics for the differentiable camera renderer."""
from __future__ import annotations


def check_rgb_camera_gradients(scene, initial, target, sample_uid, epsilon):
    import torch
    from optim import axis_angle_to_matrix

    labels = ("translation_x_m", "translation_y_m", "translation_z_m",
              "rotation_x_rad", "rotation_y_rad", "rotation_z_rad", "log_focal")
    device = initial["t"].device
    params = torch.zeros(7, dtype=initial["t"].dtype, device=device, requires_grad=True)
    common = {"scene": scene.scene_id, "sample_uid": sample_uid, "epsilon": epsilon}
    try:
        with torch.no_grad():
            target_rgb = scene.render_optimization_rgb(target)

        def loss(update):
            focal = update[6].exp()
            k = initial["K"].clone()
            k[:, 0, 0] = initial["K"][:, 0, 0] * focal
            k[:, 1, 1] = initial["K"][:, 1, 1] * focal
            cam = {"K": k, "R": initial["R"] @ axis_angle_to_matrix(update[3:6][None]),
                   "t": initial["t"] + scene.unit * update[:3]}
            return (scene.render_optimization_rgb(cam) - target_rgb).square().mean()

        gradient, = torch.autograd.grad(loss(params), params)
        rows = []
        with torch.no_grad():
            for i, label in enumerate(labels):
                delta = torch.zeros_like(params)
                delta[i] = epsilon
                numeric = float((loss(delta) - loss(-delta)) / (2 * epsilon))
                analytic = float(gradient[i])
                finite = bool(torch.isfinite(gradient[i])) and bool(torch.isfinite(torch.tensor(numeric)))
                rows.append({**common, "component": label, "analytic_gradient": analytic,
                             "finite_difference": numeric, "absolute_error": abs(analytic - numeric),
                             "relative_error": abs(analytic - numeric) / max(abs(analytic), abs(numeric), 1e-8),
                             "direction_agrees": analytic * numeric > 0 if finite else False,
                             "status": "ok" if finite else "nonfinite"})
        return rows
    except (RuntimeError, ValueError) as exc:
        return [{**common, "component": "all", "status": "unavailable", "reason": str(exc)}]
