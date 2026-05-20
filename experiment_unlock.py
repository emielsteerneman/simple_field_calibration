"""One-off: refit the tigers session with progressively more DOF free, to
diagnose whether the rms=4.4 px floor is model or clicks."""

from __future__ import annotations
import json
from pathlib import Path

import cv2
import numpy as np

from ssl_calib.field import get_points

SESSION = Path("calibrations/tigers.session.json")
IMAGE = Path("tigers.png")

CRITICAL = (
    "TopLeftCorner", "TopRightCorner", "BottomLeftCorner", "BottomRightCorner",
    "HalfwayTop", "HalfwayBottom", "LeftGoalCenter", "RightGoalCenter",
)


def fit(image_pts_np, object_pts_np, image_w, image_h, *, free_k3, free_tan, free_aspect):
    f_init = float(max(image_w, image_h))
    K_init = np.array([[f_init, 0, image_w/2], [0, f_init, image_h/2], [0, 0, 1]], dtype=np.float64)
    dist_init = np.zeros(5)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS
    if not free_aspect: flags |= cv2.CALIB_FIX_ASPECT_RATIO
    if not free_tan:    flags |= cv2.CALIB_ZERO_TANGENT_DIST
    if not free_k3:     flags |= cv2.CALIB_FIX_K3
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        [object_pts_np], [image_pts_np], (image_w, image_h),
        K_init, dist_init, flags=flags,
    )
    return rms, K, dist, rvecs[0], tvecs[0]


def main():
    session = json.loads(SESSION.read_text())
    img = cv2.imread(str(IMAGE))
    h, w = img.shape[:2]

    pts = {p.name: p for p in get_points(session.get("preset", "divB"), session.get("overrides"))}
    names, image_pts, object_pts = [], [], []
    for name, px in session["placed"].items():
        if name in pts:
            names.append(name); image_pts.append(px); object_pts.append(pts[name].p)
    image_pts_np = np.asarray(image_pts, dtype=np.float32).reshape(-1, 1, 2)
    object_pts_np = np.asarray(object_pts, dtype=np.float32).reshape(-1, 1, 3)

    print(f"\n{len(names)} placed points, image {w}x{h}\n")
    print(f"{'config':40s} {'rms':>6s}  {'fx':>9s}  {'fy':>9s}  {'k1':>9s}  {'k2':>9s}  {'k3':>9s}  {'p1':>9s}  {'p2':>9s}   Σ|err|_8")

    configs = [
        ("baseline (k1,k2)",                       dict(free_k3=False, free_tan=False, free_aspect=False)),
        ("+ k3",                                   dict(free_k3=True,  free_tan=False, free_aspect=False)),
        ("+ tangential (p1,p2)",                   dict(free_k3=False, free_tan=True,  free_aspect=False)),
        ("+ k3 + tangential",                      dict(free_k3=True,  free_tan=True,  free_aspect=False)),
        ("+ k3 + tangential + free aspect",        dict(free_k3=True,  free_tan=True,  free_aspect=True)),
    ]

    for label, kw in configs:
        rms, K, dist, rvec, tvec = fit(image_pts_np, object_pts_np, w, h, **kw)
        d = np.asarray(dist).flatten()
        k1, k2, p1, p2, k3 = d[0], d[1], d[2], d[3], d[4]
        proj, _ = cv2.projectPoints(object_pts_np, rvec, tvec, K, dist)
        err = np.linalg.norm(proj.reshape(-1, 2) - image_pts_np.reshape(-1, 2), axis=1)
        by_name = dict(zip(names, err))
        sigma8 = sum(by_name[n] for n in CRITICAL if n in by_name)
        print(f"{label:40s} {rms:6.3f}  {K[0,0]:9.1f}  {K[1,1]:9.1f}  {k1:9.4f}  {k2:9.4f}  {k3:9.4f}  {p1:9.5f}  {p2:9.5f}   {sigma8:6.2f}")

    # Per-point breakdown for the most expressive model
    rms, K, dist, rvec, tvec = fit(image_pts_np, object_pts_np, w, h, free_k3=True, free_tan=True, free_aspect=True)
    proj, _ = cv2.projectPoints(object_pts_np, rvec, tvec, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - image_pts_np.reshape(-1, 2), axis=1)
    by_name = dict(zip(names, err))
    print(f"\nper-point error with all DOF free:")
    for n in CRITICAL:
        if n in by_name:
            print(f"  {n:20s} {by_name[n]:6.2f} px")

    # And the baseline for direct comparison
    rms, K, dist, rvec, tvec = fit(image_pts_np, object_pts_np, w, h, free_k3=False, free_tan=False, free_aspect=False)
    proj, _ = cv2.projectPoints(object_pts_np, rvec, tvec, K, dist)
    err_base = np.linalg.norm(proj.reshape(-1, 2) - image_pts_np.reshape(-1, 2), axis=1)
    by_name_base = dict(zip(names, err_base))
    print(f"\nper-point error baseline:")
    for n in CRITICAL:
        if n in by_name_base:
            print(f"  {n:20s} {by_name_base[n]:6.2f} px")


if __name__ == "__main__":
    main()
