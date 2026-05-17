"""Calibration solve from named field-point placements."""

from __future__ import annotations

import math
import numpy as np
import cv2

from .field import get_points, get_lines


SAMPLES_PER_LINE = 41  # samples along each field line for bezier fitting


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


def solve(placed: dict, image_w: int, image_h: int, preset: str, overrides: dict | None) -> dict:
    """placed: {pointName: [px, py]}. Returns calibration + projections."""
    pts = {p.name: p for p in get_points(preset, overrides)}

    image_pts, object_pts = [], []
    for name, px in placed.items():
        if name not in pts:
            continue
        image_pts.append(px)
        object_pts.append(pts[name].p)

    if len(image_pts) < 4:
        raise ValueError(f"Need at least 4 placed points (have {len(image_pts)})")

    image_pts_np = np.asarray(image_pts, dtype=np.float32).reshape(-1, 1, 2)
    object_pts_np = np.asarray(object_pts, dtype=np.float32).reshape(-1, 1, 3)

    f_init = float(max(image_w, image_h))
    K_init = np.array([
        [f_init, 0, image_w / 2.0],
        [0, f_init, image_h / 2.0],
        [0, 0, 1],
    ], dtype=np.float64)

    # Pose is always free (6 dof: rvec + tvec). We then unlock more intrinsics
    # as N grows. OpenCV requires 2*N > total unknowns to solve.
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_ASPECT_RATIO   # fy = fx
        | cv2.CALIB_ZERO_TANGENT_DIST  # p1 = p2 = 0  (YAML doesn't carry these)
        | cv2.CALIB_FIX_K3             # k3 = 0       (YAML doesn't carry this)
    )
    n = len(image_pts)

    # Distortion radial: k1 from N=5, k2 from N=6.
    if n < 5:
        flags |= cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2
        distortion_dof = 0
    elif n < 6:
        flags |= cv2.CALIB_FIX_K2
        distortion_dof = 1
    else:
        distortion_dof = 2

    # Principal point: keep frozen for sparse sets (it's fragile from one view).
    # Unlock once we have enough well-distributed points to constrain it.
    if n < 9:
        flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
        free_pp = False
    else:
        free_pp = True

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        [object_pts_np], [image_pts_np],
        (image_w, image_h),
        K_init, np.zeros(5),
        flags=flags,
    )

    rvec, tvec = rvecs[0], tvecs[0]
    fx = float(K[0, 0])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    dist_flat = np.asarray(dist).flatten()
    k1 = float(dist_flat[0])
    k2 = float(dist_flat[1]) if dist_flat.size > 1 else 0.0

    R, _ = cv2.Rodrigues(rvec)
    cam_world = (-R.T @ tvec.flatten()).flatten()
    q = _rvec_to_quat(rvec)
    tvec_flat = tvec.flatten()

    # project all field lines as bezier curves
    projected_lines = []
    for line in get_lines():
        # check that both extremities exist for this preset
        endpoints = [pts[line.points[0]].p, pts[line.points[-1]].p]
        t = np.linspace(0, 1, SAMPLES_PER_LINE)
        p0 = np.asarray(endpoints[0]); p1 = np.asarray(endpoints[1])
        poly3d = (p0[None, :] + (p1 - p0)[None, :] * t[:, None]).astype(np.float32)
        img_pts, _ = cv2.projectPoints(poly3d, rvec, tvec, K, dist)
        ctrl = _fit_bezier_to_polyline(img_pts.reshape(-1, 2))
        projected_lines.append({"name": line.name, "ctrl": ctrl})

    # project every named point (so the UI can show predicted positions for un-placed ones)
    all_3d = np.asarray([pts[n].p for n in pts], dtype=np.float32).reshape(-1, 1, 3)
    proj_xy, _ = cv2.projectPoints(all_3d, rvec, tvec, K, dist)
    projected_points = {name: proj_xy[i, 0].tolist() for i, name in enumerate(pts.keys())}

    return {
        "rms_px": float(rms),
        "distortion_dof": distortion_dof,
        "free_principal_point": free_pp,
        "n_points": n,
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
