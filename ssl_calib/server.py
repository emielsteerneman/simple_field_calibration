"""aiohttp backend for the calibration tool."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
from pathlib import Path

import yaml
from aiohttp import web

from . import solve
from .field import get_lines, get_points, preset_summary


log = logging.getLogger("ssl_calib")


NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def build_app(image_path: Path, calibrations_dir: Path, cam_id: int) -> web.Application:
    static_dir = Path(__file__).parent / "static"

    async def index(request: web.Request) -> web.Response:
        return web.FileResponse(static_dir / "index.html")

    async def get_image(request: web.Request) -> web.Response:
        return web.FileResponse(image_path, headers={"Cache-Control": "no-store"})

    async def get_config(request: web.Request) -> web.Response:
        return web.json_response({
            "cam_id": cam_id,
            "image_name": image_path.name,
            "calibrations_dir": str(calibrations_dir),
            "default_name": image_path.stem,
            "presets": preset_summary(),
        })

    async def geometry(request: web.Request) -> web.Response:
        body = await request.json()
        try:
            points = get_points(body.get("preset", "divB"), body.get("overrides"))
        except KeyError as e:
            return web.json_response({"error": f"missing field {e}"}, status=400)
        lines = get_lines()
        return web.json_response({
            "points": [{"name": p.name, "p": list(p.p), "group": p.group} for p in points],
            "lines": [{"name": l.name, "points": l.points} for l in lines],
        })

    async def calibrate(request: web.Request) -> web.Response:
        body = await request.json()
        try:
            fk1 = body.get("fixed_k1")
            fk2 = body.get("fixed_k2")
            traced = body.get("traced") or {}
            use_segment = bool(traced) and fk1 is None and fk2 is None
            if use_segment:
                result = solve.solve_segment(
                    placed=body["placed"],
                    image_w=int(body["image_w"]),
                    image_h=int(body["image_h"]),
                    preset=body.get("preset", "divB"),
                    overrides=body.get("overrides"),
                    traced=traced,
                )
            else:
                result = solve.solve(
                    placed=body["placed"],
                    image_w=int(body["image_w"]),
                    image_h=int(body["image_h"]),
                    preset=body.get("preset", "divB"),
                    overrides=body.get("overrides"),
                    traced=traced or None,
                    fixed_k1=float(fk1) if fk1 is not None else None,
                    fixed_k2=float(fk2) if fk2 is not None else None,
                )
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        except Exception as e:
            log.exception("calibrate failed")
            return web.json_response({"error": str(e)}, status=500)
        return web.json_response(result)

    async def search_distortion(request: web.Request) -> web.Response:
        body = await request.json()
        try:
            ttz = body.get("target_tz")
            k1, k2 = solve.search_distortion(
                placed=body["placed"],
                image_w=int(body["image_w"]),
                image_h=int(body["image_h"]),
                preset=body.get("preset", "divB"),
                overrides=body.get("overrides"),
                target_tz=float(ttz) if ttz is not None else None,
            )
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        except Exception as e:
            log.exception("search_distortion failed")
            return web.json_response({"error": str(e)}, status=500)
        return web.json_response({"k1": k1, "k2": k2})

    async def save(request: web.Request) -> web.Response:
        body = await request.json()
        name = (body.get("name") or "").strip()
        if not NAME_RE.match(name):
            return web.json_response(
                {"error": "name must be non-empty and contain only letters, digits, dot, dash, underscore"},
                status=400,
            )
        calib = body["calibration"]
        payload = {"camera_id": cam_id, **calib}
        calibrations_dir.mkdir(parents=True, exist_ok=True)
        out_path = calibrations_dir / f"{name}.yml"
        out_path.write_text(yaml.safe_dump(payload, sort_keys=False))
        # Sidecar session so a calibration can be loaded back into the UI for refinement.
        session = {
            "image_name": image_path.name,
            "preset": body.get("preset", "divB"),
            "overrides": body.get("overrides"),
            "placed": body.get("placed", {}),
            "traced": body.get("traced", {}),
        }
        session_path = calibrations_dir / f"{name}.session.json"
        session_path.write_text(json.dumps(session, indent=2))
        log.info("wrote %s (+ %s)", out_path, session_path.name)
        return web.json_response({"ok": True, "path": str(out_path)})

    async def list_calibrations(request: web.Request) -> web.Response:
        if not calibrations_dir.exists():
            return web.json_response({"calibrations": []})
        names = sorted(p.stem.removesuffix(".session") for p in calibrations_dir.glob("*.session.json"))
        return web.json_response({"calibrations": names})

    async def get_calibration(request: web.Request) -> web.Response:
        name = request.match_info["name"]
        if not NAME_RE.match(name):
            return web.json_response({"error": "invalid name"}, status=400)
        session_path = calibrations_dir / f"{name}.session.json"
        if not session_path.exists():
            return web.json_response({"error": "not found"}, status=404)
        return web.json_response(json.loads(session_path.read_text()))

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/config", get_config)
    app.router.add_get("/image", get_image)
    app.router.add_post("/geometry", geometry)
    app.router.add_post("/calibrate", calibrate)
    app.router.add_post("/search_distortion", search_distortion)
    app.router.add_post("/save", save)
    app.router.add_get("/calibrations", list_calibrations)
    app.router.add_get("/calibrations/{name}", get_calibration)
    app.router.add_static("/static", static_dir)
    return app


def main():
    p = argparse.ArgumentParser(prog="ssl_calib")
    p.add_argument("image", type=Path, help="field photo")
    p.add_argument("--calibrations-dir", type=Path, default=Path("calibrations"),
                   help="directory where named calibration YAMLs are written")
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    if not args.image.exists():
        raise SystemExit(f"image not found: {args.image}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    app = build_app(args.image.resolve(), args.calibrations_dir.resolve(), args.cam_id)
    log.info("serving on http://%s:%d (image=%s, calibrations=%s, cam_id=%d)",
             args.host, args.port, args.image, args.calibrations_dir, args.cam_id)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
