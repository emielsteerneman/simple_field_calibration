"""World-frame (mm) → image-pixel projection from a saved calibration YAML.

The YAML is whatever `ssl_calib` saves: focal_length, principal_point_x/y,
distortion_k1/k2, q0..q3 (rotation), tx/ty/tz (translation),
pixel_image_width/height. World frame matches ssl-vision: origin at field
centre, +X toward the positive-half goal, +Y to (player's) left, +Z up,
units mm.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class Calibration:
    fx: float
    cx: float
    cy: float
    k1: float
    k2: float
    rvec: np.ndarray   # (3, 1) float64
    tvec: np.ndarray   # (3, 1) float64
    image_w: int
    image_h: int

    @property
    def K(self) -> np.ndarray:
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fx, self.cy],
            [0, 0, 1],
        ], dtype=np.float64)

    @property
    def dist(self) -> np.ndarray:
        return np.array([self.k1, self.k2, 0.0, 0.0, 0.0], dtype=np.float64)

    def scaled(self, s: float) -> "Calibration":
        """Return a copy with intrinsics + image size scaled (k1/k2 are unit-less)."""
        return Calibration(
            fx=self.fx * s, cx=self.cx * s, cy=self.cy * s,
            k1=self.k1, k2=self.k2,
            rvec=self.rvec, tvec=self.tvec,
            image_w=int(round(self.image_w * s)),
            image_h=int(round(self.image_h * s)),
        )


def _quat_to_R(q0: float, q1: float, q2: float, q3: float) -> np.ndarray:
    # (w, x, y, z) → 3x3 rotation matrix, matching the inverse of solve._rvec_to_quat
    w, x, y, z = q0, q1, q2, q3
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def load_calibration(path: Path) -> Calibration:
    d = yaml.safe_load(Path(path).read_text())
    R = _quat_to_R(d["q0"], d["q1"], d["q2"], d["q3"])
    rvec, _ = cv2.Rodrigues(R)
    tvec = np.array([[d["tx"]], [d["ty"]], [d["tz"]]], dtype=np.float64)
    return Calibration(
        fx=float(d["focal_length"]),
        cx=float(d["principal_point_x"]),
        cy=float(d["principal_point_y"]),
        k1=float(d.get("distortion_k1", 0.0)),
        k2=float(d.get("distortion_k2", 0.0)),
        rvec=rvec,
        tvec=tvec,
        image_w=int(d["pixel_image_width"]),
        image_h=int(d["pixel_image_height"]),
    )


def project(calib: Calibration, points_world_mm: np.ndarray) -> np.ndarray:
    """points_world_mm: (N, 3) float. Returns (N, 2) image pixels."""
    if len(points_world_mm) == 0:
        return np.empty((0, 2), dtype=np.float64)
    pts = np.asarray(points_world_mm, dtype=np.float64).reshape(-1, 1, 3)
    img_pts, _ = cv2.projectPoints(pts, calib.rvec, calib.tvec, calib.K, calib.dist)
    return img_pts.reshape(-1, 2)
