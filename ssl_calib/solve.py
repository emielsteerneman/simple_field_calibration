"""Calibration solve from named field-point placements.

Two solvers are available:
- solve(): cv2.calibrateCamera, fast, used when no traced beziers are present.
- solve_segment(): scipy least_squares with combined point + line residuals
  (TVCalib-style). Called automatically when traced beziers are provided.
  Line residuals compare projected 3D field-line samples against user-traced
  cubic bezier samples, breaking the (fx, tz, k1) degeneracy that plagues the
  flat-field single-image case.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import cv2

from .field import get_points, get_lines

log = logging.getLogger("ssl_calib")

SAMPLES_PER_LINE = 41   # points used to fit each *projected* line back to a bezier


def _fit_bezier_to_polyline(points: np.ndarray) -> list[list[float]]:
    """Fit a single cubic bezier to a polyline, endpoints fixed."""
    n = len(points)
    if n < 4:
        return [points[0].tolist(), points[0].tolist(), points[-1].tolist(), points[-1].tolist()]
    diffs = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(diffs)))
    if cum[-1] <= 0:
        return [points[0].tolist(), points[0].tolist(), points[-1].tolist(), points[-1].tolist()]
    t = cum / cum[-1]
    one = 1 - t
    B0 = one ** 3
    B1 = 3 * one ** 2 * t
    B2 = 3 * one * t ** 2
    B3 = t ** 3
    P0 = points[0]
    P3 = points[-1]
    rhs = points - B0[:, None] * P0 - B3[:, None] * P3
    A = np.stack([B1, B2], axis=1)
    sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    P1, P2 = sol[0], sol[1]
    return [P0.tolist(), P1.tolist(), P2.tolist(), P3.tolist()]


def _rvec_to_quat(rvec: np.ndarray) -> tuple[float, float, float, float]:
    R, _ = cv2.Rodrigues(rvec)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return ((R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    if R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s)


# Corners and halfway-line intersections matter most for field coverage.
_POINT_WEIGHTS: dict[str, float] = {
    "TopLeftCorner": 3.0, "TopRightCorner": 3.0,
    "BottomLeftCorner": 3.0, "BottomRightCorner": 3.0,
    "HalfwayTop": 3.0, "HalfwayBottom": 3.0,
}
_POINT_WEIGHT_DEFAULT = 1.0


def _build_pts(placed: dict, preset: str, overrides: dict | None):
    pts = {p.name: p for p in get_points(preset, overrides)}
    names, image_pts, object_pts = [], [], []
    for name, px in placed.items():
        if name not in pts:
            continue
        names.append(name)
        image_pts.append(px)
        object_pts.append(pts[name].p)
    return pts, names, image_pts, object_pts


def _weighted_rms(image_pts_np, object_pts_np, names, K, dist, rvec, tvec) -> float:
    proj, _ = cv2.projectPoints(object_pts_np, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    img = image_pts_np.reshape(-1, 2)
    sse = w_sum = 0.0
    for i, name in enumerate(names):
        w = _POINT_WEIGHTS.get(name, _POINT_WEIGHT_DEFAULT)
        sse += w * float(np.sum((proj[i] - img[i]) ** 2))
        w_sum += w
    return math.sqrt(sse / w_sum)


def _cv2_solve_fixed(image_pts_np, object_pts_np, image_w, image_h, k1, k2, free_pp):
    """Run cv2.calibrateCamera with k1 and k2 frozen. Returns (rms, K, dist, rvec, tvec)."""
    f_init = float(max(image_w, image_h))
    K_init = np.array([
        [f_init, 0, image_w / 2.0],
        [0, f_init, image_h / 2.0],
        [0, 0, 1],
    ], dtype=np.float64)
    dist_init = np.array([k1, k2, 0.0, 0.0, 0.0])
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K3
        | cv2.CALIB_FIX_K1
        | cv2.CALIB_FIX_K2
    )
    if not free_pp:
        flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        [object_pts_np], [image_pts_np],
        (image_w, image_h), K_init, dist_init, flags=flags,
    )
    return rms, K, dist, rvecs[0], tvecs[0]


def search_distortion(
    placed: dict,
    image_w: int, image_h: int,
    preset: str, overrides: dict | None,
    target_tz: float | None = None,
) -> tuple[float, float]:
    """Grid search over (k1, k2) with both frozen at each eval (well-conditioned).

    When target_tz is given (camera height above field in mm), a height penalty
    is added to the cost so physically implausible solutions are rejected.
    Without it the RMS landscape is monotone toward extreme k1 — degenerate.
    """
    from scipy.optimize import minimize

    pts, names, image_pts, object_pts = _build_pts(placed, preset, overrides)
    if len(image_pts) < 4:
        raise ValueError(f"Need at least 4 placed points (have {len(image_pts)})")
    n = len(image_pts)
    image_pts_np = np.asarray(image_pts, dtype=np.float32).reshape(-1, 1, 2)
    object_pts_np = np.asarray(object_pts, dtype=np.float32).reshape(-1, 1, 3)
    free_pp = n >= 9

    def cost(k1: float, k2: float) -> float:
        try:
            _, K, dist, rvec, tvec = _cv2_solve_fixed(
                image_pts_np, object_pts_np, image_w, image_h, k1, k2, free_pp)
        except Exception:
            return 1e6
        c = _weighted_rms(image_pts_np, object_pts_np, names, K, dist, rvec, tvec)
        if target_tz is not None:
            R, _ = cv2.Rodrigues(rvec)
            cam_tz = float((-R.T @ tvec.flatten())[2])
            tz_frac = (cam_tz - target_tz) / max(target_tz, 1.0)
            c += tz_frac ** 2
        return c

    # Full-spectrum grid: 150 × 100 = 15 000 evals ≈ 21 s
    k1_vals = np.linspace(-0.8, 0.3, 150)
    k2_vals = np.linspace(-0.5, 1.0, 100)
    best_cost, best_k1, best_k2 = 1e9, 0.0, 0.0
    for k1 in k1_vals:
        for k2 in k2_vals:
            c = cost(float(k1), float(k2))
            if c < best_cost:
                best_cost, best_k1, best_k2 = c, float(k1), float(k2)

    log.info("grid: best cost=%.3f k1=%.4f k2=%.4f", best_cost, best_k1, best_k2)

    # Polish around grid winner with Nelder-Mead (shape (N+1, N) = (3, 2))
    step_k1 = float(k1_vals[1] - k1_vals[0])
    step_k2 = float(k2_vals[1] - k2_vals[0])
    initial_simplex = np.array([
        [best_k1,             best_k2            ],
        [best_k1 + step_k1,   best_k2            ],
        [best_k1,             best_k2 + step_k2  ],
    ])
    result = minimize(
        lambda x: cost(float(x[0]), float(x[1])),
        x0=[best_k1, best_k2],
        method="Nelder-Mead",
        options={"xatol": 0.0005, "fatol": 0.002, "maxiter": 300,
                 "initial_simplex": initial_simplex},
    )
    k1 = float(np.clip(result.x[0], -0.8, 0.3))
    k2 = float(np.clip(result.x[1], -0.5, 1.0))
    log.info("polish: best cost=%.3f k1=%.4f k2=%.4f", result.fun, k1, k2)
    return k1, k2


def solve(
    placed: dict,
    image_w: int, image_h: int,
    preset: str, overrides: dict | None,
    traced: dict | None = None,
    fixed_k1: float | None = None,
    fixed_k2: float | None = None,
) -> dict:
    """placed: {pointName: [px, py]}."""
    pts, _names, image_pts, object_pts = _build_pts(placed, preset, overrides)

    if len(image_pts) < 4:
        raise ValueError(f"Need at least 4 placed points (have {len(image_pts)})")

    image_pts_np = np.asarray(image_pts, dtype=np.float32).reshape(-1, 1, 2)
    object_pts_np = np.asarray(object_pts, dtype=np.float32).reshape(-1, 1, 3)

    n = len(image_pts)
    n_lines = sum(1 for c in (traced or {}).values()
                  if np.asarray(c, dtype=np.float64).shape == (4, 2))

    log.info("solve: %d points, %d traced lines, image %dx%d", n, n_lines, image_w, image_h)

    both_fixed = fixed_k1 is not None and fixed_k2 is not None
    free_k1 = n >= 5 and fixed_k1 is None
    free_k2 = n >= 6 and fixed_k2 is None and not both_fixed
    free_pp = n >= 9
    distortion_dof = (1 if free_k1 else 0) + (1 if free_k2 else 0)

    if both_fixed:
        rms, K, dist, rvec, tvec = _cv2_solve_fixed(
            image_pts_np, object_pts_np, image_w, image_h,
            fixed_k1, fixed_k2, free_pp,
        )
        log.info("cv2 solve: fixed k1=%.4f k2=%.4f pp=%s", fixed_k1, fixed_k2, free_pp)
    else:
        f_init = float(max(image_w, image_h))
        K_init = np.array([
            [f_init, 0, image_w / 2.0],
            [0, f_init, image_h / 2.0],
            [0, 0, 1],
        ], dtype=np.float64)
        dist_init = np.array([
            fixed_k1 if fixed_k1 is not None else 0.0,
            fixed_k2 if fixed_k2 is not None else 0.0,
            0.0, 0.0, 0.0,
        ])
        flags = (
            cv2.CALIB_USE_INTRINSIC_GUESS
            | cv2.CALIB_FIX_ASPECT_RATIO
            | cv2.CALIB_ZERO_TANGENT_DIST
            | cv2.CALIB_FIX_K3
        )
        if not free_k1: flags |= cv2.CALIB_FIX_K1
        if not free_k2: flags |= cv2.CALIB_FIX_K2
        if not free_pp: flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
        log.info("cv2 solve: free k1=%s k2=%s pp=%s", free_k1, free_k2, free_pp)
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
            [object_pts_np], [image_pts_np],
            (image_w, image_h), K_init, dist_init, flags=flags,
        )
        rvec, tvec = rvecs[0], tvecs[0]

    fx = float(K[0, 0])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    dist_flat = np.asarray(dist).flatten()
    k1 = float(dist_flat[0])
    k2 = float(dist_flat[1]) if dist_flat.size > 1 else 0.0
    log.info("result: rms=%.3f px  fx=%.1f  k1=%.4f  k2=%.4f", rms, fx, k1, k2)

    R, _ = cv2.Rodrigues(rvec)
    cam_world = (-R.T @ tvec.flatten()).flatten()
    q = _rvec_to_quat(rvec)
    tvec_flat = tvec.flatten()

    projected_lines = []
    for line in get_lines():
        endpoints = [pts[line.points[0]].p, pts[line.points[-1]].p]
        t = np.linspace(0, 1, SAMPLES_PER_LINE)
        p0 = np.asarray(endpoints[0]); p1 = np.asarray(endpoints[1])
        poly3d = (p0[None, :] + (p1 - p0)[None, :] * t[:, None]).astype(np.float32)
        img_proj, _ = cv2.projectPoints(poly3d, rvec, tvec, K, dist)
        ctrl = _fit_bezier_to_polyline(img_proj.reshape(-1, 2))
        projected_lines.append({"name": line.name, "ctrl": ctrl})

    all_3d = np.asarray([pts[n].p for n in pts], dtype=np.float32).reshape(-1, 1, 3)
    proj_xy, _ = cv2.projectPoints(all_3d, rvec, tvec, K, dist)
    projected_points = {name: proj_xy[i, 0].tolist() for i, name in enumerate(pts.keys())}

    return {
        "rms_px": float(rms),
        "distortion_dof": distortion_dof,
        "fixed_k1": fixed_k1,
        "fixed_k2": fixed_k2,
        "free_principal_point": free_pp,
        "n_points": n,
        "n_lines": n_lines,
        "calibration": {
            "focal_length": fx,
            "principal_point_x": cx,
            "principal_point_y": cy,
            "distortion_k1": k1,
            "distortion_k2": k2,
            "q0": q[0], "q1": q[1], "q2": q[2], "q3": q[3],
            "tx": float(tvec_flat[0]),
            "ty": float(tvec_flat[1]),
            "tz": float(tvec_flat[2]),
            "derived_camera_world_tx": float(cam_world[0]),
            "derived_camera_world_ty": float(cam_world[1]),
            "derived_camera_world_tz": float(cam_world[2]),
            "pixel_image_width": image_w,
            "pixel_image_height": image_h,
        },
        "projected_lines": projected_lines,
        "projected_points": projected_points,
    }


# ── segment-reprojection solver ───────────────────────────────────────────────

_SEG_SAMPLES = 20   # bezier / line samples per traced segment
_LINE_WEIGHT = 1.0  # relative to a single unweighted point residual


def _eval_bezier(ctrl: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Evaluate cubic bezier at t ∈ [0,1]. ctrl: (4,2), returns (N,2)."""
    one = 1 - t
    return (one**3)[:, None] * ctrl[0] + \
           (3 * one**2 * t)[:, None] * ctrl[1] + \
           (3 * one * t**2)[:, None] * ctrl[2] + \
           (t**3)[:, None] * ctrl[3]


def _project(pts3d: np.ndarray, rvec: np.ndarray, tvec: np.ndarray,
             fx: float, cx: float, cy: float,
             k1: float, k2: float) -> np.ndarray:
    """Project (N,3) world points to (N,2) image pixels using OpenCV model."""
    K = np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]], dtype=np.float64)
    dist = np.array([k1, k2, 0.0, 0.0, 0.0])
    proj, _ = cv2.projectPoints(
        pts3d.astype(np.float32).reshape(-1, 1, 3),
        rvec, tvec, K, dist,
    )
    return proj.reshape(-1, 2)


def _unpack(x: np.ndarray):
    """Unpack parameter vector → (rvec, tvec, fx, cx, cy, k1, k2)."""
    rvec = x[0:3].reshape(3, 1)
    tvec = x[3:6].reshape(3, 1)
    fx, cx, cy, k1, k2 = float(x[6]), float(x[7]), float(x[8]), float(x[9]), float(x[10])
    return rvec, tvec, fx, cx, cy, k1, k2


def solve_segment(
    placed: dict,
    image_w: int, image_h: int,
    preset: str, overrides: dict | None,
    traced: dict,
) -> dict:
    """Joint point+line solver using scipy least_squares.

    For each user-traced cubic bezier (a field line), we sample both the
    bezier and the corresponding 3D line at the same t-values and treat the
    image-space difference as additional residuals. This breaks the
    (fx, tz, k1) degeneracy that the flat single-plane calibration suffers.
    """
    from scipy.optimize import least_squares

    pts, names, image_pts, object_pts = _build_pts(placed, preset, overrides)
    if len(image_pts) < 4:
        raise ValueError(f"Need at least 4 placed points (have {len(image_pts)})")

    image_pts_np = np.asarray(image_pts, dtype=np.float64)   # (N,2)
    object_pts_np = np.asarray(object_pts, dtype=np.float64)  # (N,3)
    n = len(image_pts)

    # Build line residual targets from traced beziers
    all_lines = {l.name: l for l in get_lines()}
    seg_targets: list[np.ndarray] = []   # image coords, (S,2) each
    seg_3d: list[np.ndarray] = []        # 3D world coords, (S,3) each
    seg_names: list[str] = []
    t_samp = np.linspace(0, 1, _SEG_SAMPLES)

    for line_name, ctrl_raw in traced.items():
        ctrl = np.asarray(ctrl_raw, dtype=np.float64)
        if ctrl.shape != (4, 2):
            continue
        if line_name not in all_lines:
            continue
        line = all_lines[line_name]
        p0 = np.asarray(pts[line.points[0]].p, dtype=np.float64)
        p1 = np.asarray(pts[line.points[-1]].p, dtype=np.float64)
        seg_targets.append(_eval_bezier(ctrl, t_samp))          # (S,2) image
        seg_3d.append(p0 + (p1 - p0) * t_samp[:, None])        # (S,3) world
        seg_names.append(line_name)

    n_segs = len(seg_targets)
    log.info("solve_segment: %d points, %d traced segments, image %dx%d",
             n, n_segs, image_w, image_h)

    # Point weights — same as _POINT_WEIGHTS
    pt_w = np.array([math.sqrt(_POINT_WEIGHTS.get(nm, _POINT_WEIGHT_DEFAULT))
                     for nm in names])  # (N,) applied per coordinate

    def residuals(x: np.ndarray) -> np.ndarray:
        rvec, tvec, fx, cx, cy, k1, k2 = _unpack(x)
        if fx < 50 or fx > 200_000:
            return np.full(2 * n + 2 * n_segs * _SEG_SAMPLES, 1e4)
        try:
            proj_pts = _project(object_pts_np, rvec, tvec, fx, cx, cy, k1, k2)
        except Exception:
            return np.full(2 * n + 2 * n_segs * _SEG_SAMPLES, 1e4)

        # Point residuals (weighted)
        pt_res = (proj_pts - image_pts_np) * pt_w[:, None]   # (N,2)

        # Segment residuals
        seg_res_parts = []
        for tgt, line3d in zip(seg_targets, seg_3d):
            try:
                proj_line = _project(line3d, rvec, tvec, fx, cx, cy, k1, k2)
            except Exception:
                seg_res_parts.append(np.full((_SEG_SAMPLES, 2), 1e4))
                continue
            seg_res_parts.append((proj_line - tgt) * _LINE_WEIGHT)  # (S,2)

        parts = [pt_res.ravel()]
        if seg_res_parts:
            parts.append(np.concatenate([s.ravel() for s in seg_res_parts]))
        return np.concatenate(parts)

    # Bounds: prevent runaway (rvec uses full rotation range; tvec generous for ceiling cams)
    lo = np.array([-4.0]*3 + [-1e6]*3 + [50,    -image_w,  -image_h, -1.5, -1.0])
    hi = np.array([ 4.0]*3 + [ 1e6]*3 + [200_000, 2*image_w, 2*image_h,  0.5,  2.0])

    # Try multiple k1 seeds to escape the degenerate k1≈0 basin
    _k1_seeds = [-0.5, -0.3, -0.15, 0.0, 0.1]
    best_result, best_cost = None, np.inf
    for k1_seed in _k1_seeds:
        rms0, K0, dist0, rvec0, tvec0 = _cv2_solve_fixed(
            image_pts_np.reshape(-1, 1, 2).astype(np.float32),
            object_pts_np.reshape(-1, 1, 3).astype(np.float32),
            image_w, image_h, k1_seed, 0.0, False,
        )
        x0 = np.concatenate([
            rvec0.flatten(), tvec0.flatten(),
            [float(K0[0, 0]), image_w / 2.0, image_h / 2.0, k1_seed, 0.0],
        ])
        x0 = np.clip(x0, lo, hi)
        r = least_squares(
            residuals, x0,
            bounds=(lo, hi),
            method="trf",
            ftol=1e-8, xtol=1e-8, gtol=1e-8,
            max_nfev=2000,
            x_scale="jac",   # auto-rescale to handle mm vs radian vs pixel mix
            loss="linear",
        )
        log.debug("seed k1=%.2f → cost=%.1f nfev=%d", k1_seed, r.cost, r.nfev)
        if r.cost < best_cost:
            best_cost, best_result = r.cost, r
    result = best_result
    log.info("solve_segment: best_cost=%.3f nfev_total≤%d", best_cost, len(_k1_seeds) * 2000)

    rvec, tvec, fx, cx, cy, k1, k2 = _unpack(result.x)
    K = np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]], dtype=np.float64)
    dist = np.array([k1, k2, 0.0, 0.0, 0.0])

    # Compute plain pixel RMS on placed points for UI display
    proj_pts = _project(object_pts_np, rvec, tvec, fx, cx, cy, k1, k2)
    rms_px = float(np.sqrt(np.mean(np.sum((proj_pts - image_pts_np)**2, axis=1))))

    distortion_dof = 2
    n_lines = n_segs

    R, _ = cv2.Rodrigues(rvec)
    cam_world = (-R.T @ tvec.flatten()).flatten()
    q = _rvec_to_quat(rvec)
    tvec_flat = tvec.flatten()
    log.info("result: rms=%.3f px  fx=%.1f  k1=%.4f  k2=%.4f  tz=%.0f mm",
             rms_px, fx, k1, k2, cam_world[2])

    # Project all field lines and points for overlay
    projected_lines = []
    for line in get_lines():
        endpoints = [pts[line.points[0]].p, pts[line.points[-1]].p]
        t = np.linspace(0, 1, SAMPLES_PER_LINE)
        p0 = np.asarray(endpoints[0]); p1 = np.asarray(endpoints[1])
        poly3d = (p0[None, :] + (p1 - p0)[None, :] * t[:, None])
        img_proj = _project(poly3d, rvec, tvec, fx, cx, cy, k1, k2)
        ctrl = _fit_bezier_to_polyline(img_proj)
        projected_lines.append({"name": line.name, "ctrl": ctrl})

    all_3d = np.asarray([pts[nm].p for nm in pts], dtype=np.float64)
    proj_all = _project(all_3d, rvec, tvec, fx, cx, cy, k1, k2)
    projected_points = {nm: proj_all[i].tolist() for i, nm in enumerate(pts.keys())}

    return {
        "rms_px": rms_px,
        "distortion_dof": distortion_dof,
        "fixed_k1": None,
        "fixed_k2": None,
        "free_principal_point": True,
        "n_points": n,
        "n_lines": n_lines,
        "segment_solver": True,
        "calibration": {
            "focal_length": fx,
            "principal_point_x": cx,
            "principal_point_y": cy,
            "distortion_k1": k1,
            "distortion_k2": k2,
            "q0": q[0], "q1": q[1], "q2": q[2], "q3": q[3],
            "tx": float(tvec_flat[0]),
            "ty": float(tvec_flat[1]),
            "tz": float(tvec_flat[2]),
            "derived_camera_world_tx": float(cam_world[0]),
            "derived_camera_world_ty": float(cam_world[1]),
            "derived_camera_world_tz": float(cam_world[2]),
            "pixel_image_width": image_w,
            "pixel_image_height": image_h,
        },
        "projected_lines": projected_lines,
        "projected_points": projected_points,
    }
