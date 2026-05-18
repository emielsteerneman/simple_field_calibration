"""Render an SSL log against a calibrated background image.

    uv run python -m ssl_calib.playback \\
        --log ssl_logs/match.log.gz \\
        --calib calibrations/table.yml \\
        --image table.png \\
        --out playback.mp4 \\
        [--start 0:30] [--end 1:15] [--fps 30] [--speed 1.0]
        [--scale 1.0] [--conf-min 0.5] [--no-lines]

Time syntax follows ffmpeg: `42`, `42.5`, `1:23`, `1:23:45`. Both --start
and --end are optional; omit either to start from the log's first tracker
frame or run to the end.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator, Protocol

import cv2
import numpy as np

from .log_reader import LogMessage, MSG_VISION_TRACKER_2020, iter_messages
from .projector import Calibration, load_calibration
from .proto import TrackerWrapperPacket
from .renderer import Frame, draw_field_lines, draw_frame, frame_from_tracked


# ── time parsing ─────────────────────────────────────────────────────────

def parse_time(spec: str) -> float:
    """ffmpeg-ish time spec → seconds. Accepts `S[.s]`, `M:S`, `H:M:S`."""
    parts = spec.split(":")
    if not 1 <= len(parts) <= 3:
        raise argparse.ArgumentTypeError(f"bad time: {spec!r}")
    parts = [float(p) for p in parts]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    h, m, s = parts
    return h * 3600 + m * 60 + s


# ── output sinks (swap MP4 for cv2.imshow later) ─────────────────────────

class Sink(Protocol):
    def write(self, frame: np.ndarray) -> bool: ...  # False = stop early
    def close(self) -> None: ...


class FfmpegSink:
    """Pipe raw BGR frames to ffmpeg for x264 encoding. ~10× faster than
    cv2.VideoWriter's mp4v fallback, and smaller files."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found on PATH")
        path.parent.mkdir(parents=True, exist_ok=True)
        w, h = size
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(path),
        ]
        # x264 requires even dimensions for yuv420p.
        if w % 2 or h % 2:
            raise RuntimeError(f"frame size {w}x{h} must be even for yuv420p; "
                               "adjust --scale slightly")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.path = path

    def write(self, frame: np.ndarray) -> bool:
        self.proc.stdin.write(frame.tobytes())
        return True

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait()


class LiveSink:
    """Reserved for future use — cv2.imshow window. Not exercised by the CLI yet."""
    def __init__(self, window_name: str = "ssl_calib playback"):
        self.window_name = window_name
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    def write(self, frame: np.ndarray) -> bool:
        cv2.imshow(self.window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        return key not in (ord("q"), 27)

    def close(self) -> None:
        cv2.destroyWindow(self.window_name)


# ── frame stream ─────────────────────────────────────────────────────────

def iter_tracked_frames(
    log_path: Path, start_s: float, end_s: float | None, source_uuid: str | None
) -> Iterator[tuple[float, Frame]]:
    """Yield (t_seconds_from_log_start, Frame) from tracker (vision_tracker_2020)
    messages — these are whole-field merged, so no per-camera filtering.

    If source_uuid is None we lock onto the first tracker source we see and
    ignore others (multiple trackers may broadcast in parallel)."""
    t0_ns: int | None = None
    locked_uuid: str | None = source_uuid
    for msg in iter_messages(log_path):
        if msg.type_id != MSG_VISION_TRACKER_2020:
            continue
        if t0_ns is None:
            t0_ns = msg.timestamp_ns
        t = (msg.timestamp_ns - t0_ns) * 1e-9
        if t < start_s:
            continue
        if end_s is not None and t > end_s:
            return
        wrapper = TrackerWrapperPacket()
        wrapper.ParseFromString(msg.payload)
        if locked_uuid is None:
            locked_uuid = wrapper.uuid
        elif wrapper.uuid != locked_uuid:
            continue
        if not wrapper.HasField("tracked_frame"):
            continue
        yield t, frame_from_tracked(wrapper.tracked_frame)


def render_to_sink(
    log_path: Path, calib: Calibration, image: np.ndarray, sink: Sink, *,
    fps: float, start_s: float, end_s: float | None,
    conf_min: float, source_uuid: str | None = None, speed: float = 1.0,
) -> int:
    """Stream the log, render one output frame per 1/fps of *output* time.

    `speed` advances log time by `speed / fps` per output frame, so speed=2.0
    plays at 2× (30 s of log → 15 s of video) and 0.5 is slow-mo."""
    dt = speed / fps
    next_t = start_s
    latest: Frame | None = None
    n_written = 0
    last_log = time.monotonic()

    for t, frame in iter_tracked_frames(log_path, start_s, end_s, source_uuid):
        latest = frame
        # Emit any output frames whose target time we've now passed.
        while latest is not None and next_t <= t:
            img = draw_frame(image, latest, calib, conf_min=conf_min)
            _stamp(img, next_t - start_s)
            if not sink.write(img):
                return n_written
            n_written += 1
            next_t += dt
            now = time.monotonic()
            if now - last_log > 1.0:
                print(f"  wrote {n_written} frames ({(next_t - start_s):.1f}s)", file=sys.stderr)
                last_log = now
    return n_written


def _stamp(img: np.ndarray, t_seconds: float) -> None:
    txt = f"{int(t_seconds // 60):02d}:{t_seconds % 60:06.3f}"
    cv2.putText(img, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (52, 216, 255), 1, cv2.LINE_AA)


def _resolve_preset(calib_path: Path, override: str | None) -> tuple[str | None, dict | None]:
    """Find the field preset to use for the line overlay.

    Priority: explicit --preset flag → sidecar `<calib>.session.json` → none.
    Returns (preset, overrides). overrides is the custom-geometry dict if the
    session used `custom`, else None.
    """
    if override:
        return override, None
    sidecar = calib_path.with_suffix("").parent / f"{calib_path.stem}.session.json"
    if sidecar.exists():
        s = json.loads(sidecar.read_text())
        return s.get("preset"), s.get("overrides")
    return None, None


# ── CLI ──────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(prog="ssl_calib.playback", description=__doc__.split("\n", 1)[0])
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--calib", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("playback.mp4"))
    p.add_argument("--start", type=parse_time, default=0.0, help="ffmpeg time (e.g. 1:30)")
    p.add_argument("--end", type=parse_time, default=None)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--speed", type=float, default=1.0,
                   help="playback speed (2.0 = 2x faster, 0.5 = slow-mo). Trims output length, not fps.")
    p.add_argument("--source-uuid", default=None,
                   help="lock onto a specific tracker source uuid; otherwise the first one seen")
    p.add_argument("--conf-min", type=float, default=0.5,
                   help="minimum visibility (0..1) for a tracked robot/ball to be drawn")
    p.add_argument("--scale", type=float, default=1.0,
                   help="resize background + intrinsics by this factor (e.g. 0.5 for fast preview)")
    p.add_argument("--no-lines", action="store_true",
                   help="skip drawing the projected field lines")
    p.add_argument("--preset", default=None,
                   help="field preset for line overlay; defaults to whatever the calibration's "
                        "session sidecar used (calibrations/<name>.session.json)")
    args = p.parse_args()

    calib = load_calibration(args.calib)
    image = cv2.imread(str(args.image))
    if image is None:
        raise SystemExit(f"cannot read image: {args.image}")
    if (image.shape[1], image.shape[0]) != (calib.image_w, calib.image_h):
        print(f"warning: image is {image.shape[1]}x{image.shape[0]} but calibration "
              f"was for {calib.image_w}x{calib.image_h}", file=sys.stderr)

    if args.scale != 1.0:
        calib = calib.scaled(args.scale)
        image = cv2.resize(image, (calib.image_w, calib.image_h), interpolation=cv2.INTER_AREA)

    # Even dimensions for x264 yuv420p.
    h, w = image.shape[:2]
    if w % 2 or h % 2:
        image = image[: h - (h % 2), : w - (w % 2)]
        calib = Calibration(calib.fx, calib.cx, calib.cy, calib.k1, calib.k2,
                            calib.rvec, calib.tvec, image.shape[1], image.shape[0])

    # Bake field lines into the background once (they're static across frames).
    if not args.no_lines:
        preset, overrides = _resolve_preset(args.calib, args.preset)
        if preset is not None:
            draw_field_lines(image, calib, preset, overrides)
        else:
            print("note: no preset found in session sidecar and --preset not given; "
                  "skipping field lines", file=sys.stderr)

    sink = FfmpegSink(args.out, fps=args.fps, size=(image.shape[1], image.shape[0]))
    try:
        n = render_to_sink(
            args.log, calib, image, sink,
            fps=args.fps,
            start_s=args.start, end_s=args.end,
            conf_min=args.conf_min,
            source_uuid=args.source_uuid,
            speed=args.speed,
        )
    finally:
        sink.close()
    duration = n / args.fps
    print(f"wrote {args.out} — {n} frames @ {args.fps} fps ({duration:.2f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
