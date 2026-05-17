"""Overlay SSL detections (robots + ball) on a background image."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .field import get_lines, get_points
from .projector import Calibration, project


ROBOT_RADIUS_MM = 90.0    # SSL robot radius
ROBOT_HEIGHT_MM = 150.0   # for the top-of-robot circle
BALL_RADIUS_MM = 21.5
FIELD_LINE_SAMPLES = 32   # samples along each field line for curved projection


@dataclass
class Frame:
    robots_yellow: list[tuple[int, float, float, float, float]]  # id, x, y, orient, conf
    robots_blue:   list[tuple[int, float, float, float, float]]
    balls:         list[tuple[float, float, float, float]]       # x, y, z, conf


def frame_from_detection(det) -> Frame:
    """Convert a protobuf SSL_DetectionFrame (vision 2014, mm) into a Frame."""
    yellow = [(r.robot_id, r.x, r.y, r.orientation if r.HasField("orientation") else 0.0, r.confidence)
              for r in det.robots_yellow]
    blue   = [(r.robot_id, r.x, r.y, r.orientation if r.HasField("orientation") else 0.0, r.confidence)
              for r in det.robots_blue]
    balls  = [(b.x, b.y, b.z if b.HasField("z") else 0.0, b.confidence) for b in det.balls]
    return Frame(robots_yellow=yellow, robots_blue=blue, balls=balls)


# Tracker (TrackedFrame, vision_tracker_2020) reports positions in *metres* —
# we project in mm everywhere else, so convert at the boundary.
_M_TO_MM = 1000.0
_TEAM_YELLOW = 1
_TEAM_BLUE = 2


def frame_from_tracked(tracked) -> Frame:
    """Convert a protobuf TrackedFrame (whole-field merged, metres) into a Frame.

    Visibility (0..1) is mapped to the 'confidence' slot so existing conf_min
    filtering still works."""
    yellow: list = []
    blue: list = []
    for r in tracked.robots:
        vis = r.visibility if r.HasField("visibility") else 1.0
        entry = (r.robot_id.id, r.pos.x * _M_TO_MM, r.pos.y * _M_TO_MM, r.orientation, vis)
        if r.robot_id.team_color == _TEAM_YELLOW:
            yellow.append(entry)
        elif r.robot_id.team_color == _TEAM_BLUE:
            blue.append(entry)
    balls: list = []
    for b in tracked.balls:
        vis = b.visibility if b.HasField("visibility") else 1.0
        balls.append((b.pos.x * _M_TO_MM, b.pos.y * _M_TO_MM, b.pos.z * _M_TO_MM, vis))
    return Frame(robots_yellow=yellow, robots_blue=blue, balls=balls)


YELLOW = (40, 220, 240)   # BGR
BLUE   = (240, 150, 60)
ORANGE = (60, 140, 240)
BLACK  = (0, 0, 0)
CYAN   = (255, 216, 52)


def draw_field_lines(img: np.ndarray, calib: Calibration, preset: str,
                     overrides: dict | None = None, *, color=CYAN, thickness: int = 1) -> None:
    """Project ssl-vision field lines onto img (in place). Each line is sampled
    along its world segment and projected through the distortion model, so the
    curves bend like the real lens."""
    pts = {p.name: p for p in get_points(preset, overrides)}
    for line in get_lines():
        a = np.asarray(pts[line.points[0]].p)
        b = np.asarray(pts[line.points[-1]].p)
        t = np.linspace(0, 1, FIELD_LINE_SAMPLES)
        poly3d = a[None, :] + (b - a)[None, :] * t[:, None]
        img_pts = project(calib, poly3d).astype(np.int32)
        cv2.polylines(img, [img_pts], isClosed=False, color=color,
                      thickness=thickness, lineType=cv2.LINE_AA)


def _polyline_world_disc(cx: float, cy: float, z: float, r: float, n: int = 36) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t), np.full_like(t, z)], axis=1)


def draw_frame(img: np.ndarray, frame: Frame, calib: Calibration, *,
               conf_min: float = 0.0) -> np.ndarray:
    """Return a copy of img with the frame's detections drawn over it."""
    out = img.copy()

    # Robots: floor disc + top disc + heading line.
    for team, color in ((frame.robots_yellow, YELLOW), (frame.robots_blue, BLUE)):
        for rid, x, y, orient, conf in team:
            if conf < conf_min:
                continue
            disc_floor = _polyline_world_disc(x, y, 0.0, ROBOT_RADIUS_MM)
            disc_top   = _polyline_world_disc(x, y, ROBOT_HEIGHT_MM, ROBOT_RADIUS_MM)
            p_floor = project(calib, disc_floor).astype(np.int32)
            p_top   = project(calib, disc_top).astype(np.int32)
            cv2.polylines(out, [p_floor], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
            cv2.polylines(out, [p_top],   isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
            # Heading: a short segment on top of the robot.
            head_world = np.array([
                [x, y, ROBOT_HEIGHT_MM],
                [x + ROBOT_RADIUS_MM * np.cos(orient), y + ROBOT_RADIUS_MM * np.sin(orient), ROBOT_HEIGHT_MM],
            ])
            p_head = project(calib, head_world).astype(np.int32)
            cv2.line(out, tuple(p_head[0]), tuple(p_head[1]), color, 2, cv2.LINE_AA)
            # Id label at robot centre, on top.
            centre = project(calib, np.array([[x, y, ROBOT_HEIGHT_MM]]))[0]
            cv2.putText(out, str(rid), (int(centre[0]) - 6, int(centre[1]) + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLACK, 3, cv2.LINE_AA)
            cv2.putText(out, str(rid), (int(centre[0]) - 6, int(centre[1]) + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # Ball: orange spike from the ball straight up to the top of the frame,
    # then a small filled disc on top.
    for bx, by, bz, conf in frame.balls:
        if conf < conf_min:
            continue
        ball_centre = project(calib, np.array([[bx, by, bz]]))[0]
        bx_px, by_px = int(round(ball_centre[0])), int(round(ball_centre[1]))
        cv2.line(out, (bx_px, 0), (bx_px, by_px), ORANGE, 2, cv2.LINE_AA)
        disc = _polyline_world_disc(bx, by, bz, BALL_RADIUS_MM)
        p = project(calib, disc).astype(np.int32)
        cv2.fillPoly(out, [p], ORANGE)
        cv2.polylines(out, [p], isClosed=True, color=BLACK, thickness=1, lineType=cv2.LINE_AA)

    return out
