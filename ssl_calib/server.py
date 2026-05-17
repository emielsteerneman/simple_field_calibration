"""aiohttp backend for the calibration tool."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

import yaml
from aiohttp import web

from . import solve
from .field import get_lines, get_points, preset_summary


log = logging.getLogger("ssl_calib")


def build_app(image_path: Path, out_path: Path, cam_id: int) -> web.Application:
    static_dir = Path(__file__).parent / "static"

    async def index(request: web.Request) -> web.Response:
        return web.FileResponse(static_dir / "index.html")

    async def get_image(request: web.Request) -> web.Response:
        return web.FileResponse(image_path, headers={"Cache-Control": "no-store"})

    async def get_config(request: web.Request) -> web.Response:
        return web.json_response({
            "cam_id": cam_id,
            "image_name": image_path.name,
            "out_path": str(out_path),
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
            result = solve.solve(
                placed=body["placed"],
                image_w=int(body["image_w"]),
                image_h=int(body["image_h"]),
                preset=body.get("preset", "divB"),
                overrides=body.get("overrides"),
            )
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        except Exception as e:
            log.exception("calibrate failed")
            return web.json_response({"error": str(e)}, status=500)
        return web.json_response(result)

    async def save(request: web.Request) -> web.Response:
        body = await request.json()
        calib = body["calibration"]
        payload = {"camera_id": cam_id, **calib}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(yaml.safe_dump(payload, sort_keys=False))
        log.info("wrote %s", out_path)
        return web.json_response({"ok": True, "path": str(out_path)})

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/config", get_config)
    app.router.add_get("/image", get_image)
    app.router.add_post("/geometry", geometry)
    app.router.add_post("/calibrate", calibrate)
    app.router.add_post("/save", save)
    app.router.add_static("/static", static_dir)
    return app


def main():
    p = argparse.ArgumentParser(prog="ssl_calib")
    p.add_argument("image", type=Path, help="field photo")
    p.add_argument("--out", type=Path, default=Path("calibration.yml"))
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    if not args.image.exists():
        raise SystemExit(f"image not found: {args.image}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = build_app(args.image.resolve(), args.out.resolve(), args.cam_id)
    log.info("serving on http://%s:%d (image=%s, out=%s, cam_id=%d)",
             args.host, args.port, args.image, args.out, args.cam_id)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
