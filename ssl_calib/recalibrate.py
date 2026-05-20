"""Run the calibration solver directly from a saved session, no UI.

A session is the JSON sidecar written next to <name>.yml by the web UI; it
stores the placed field points. This entry point reruns the solver against
that fixed input — useful for tweaking solver constants or batching against
the same image without spinning up the browser.

Usage:
    uv run python -m ssl_calib.recalibrate calibrations/cam0.session.json \\
        --image path/to/field_photo.jpg
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import yaml

from . import solve


log = logging.getLogger("ssl_calib.recalibrate")


def _image_dims(path: Path) -> tuple[int, int]:
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"could not read image: {path}")
    h, w = img.shape[:2]
    return w, h


def main():
    p = argparse.ArgumentParser(prog="ssl_calib.recalibrate")
    p.add_argument("session", type=Path, help="path to <name>.session.json")
    p.add_argument("--image", type=Path, required=True, help="field photo for the session")
    p.add_argument("--out", type=Path, default=None,
                   help="optional path to write the resulting calibration yaml")
    p.add_argument("--cam-id", type=int, default=0)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if not args.session.exists():
        raise SystemExit(f"session not found: {args.session}")

    session = json.loads(args.session.read_text())
    w, h = _image_dims(args.image)
    placed = session.get("placed") or {}
    log.info("loaded %s (image %dx%d, %d placed)", args.session.name, w, h, len(placed))

    result = solve.solve(
        placed=placed,
        image_w=w, image_h=h,
        preset=session.get("preset", "divB"),
        overrides=session.get("overrides"),
    )
    c = result["calibration"]
    log.info("rms=%.3f px  fx=%.1f  k1=%.4f  k2=%.4f  tz=%.0f mm",
             result["rms_px"], c["focal_length"],
             c["distortion_k1"], c["distortion_k2"],
             c["derived_camera_world_tz"])

    if args.out:
        payload = {"camera_id": args.cam_id, **c}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(yaml.safe_dump(payload, sort_keys=False))
        log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
