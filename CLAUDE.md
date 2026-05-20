# CLAUDE.md — context for AI coding sessions

This file orients an AI agent dropped into this repo. Read it before
making changes. Update it when invariants change.

## What this is

A small standalone web app for **single-image SSL camera calibration**.
A user opens a still photo of an SSL field in their browser, places named
field points, and the server runs `cv2.calibrateCamera` to recover camera
intrinsics + pose + radial distortion. Output is a YAML calibration file
consumed by downstream SSL tooling.

It is intentionally tiny: ~1700 lines total, single-page, no build step,
no frontend framework, no database, no auth.

## Stack

- **Backend:** Python 3.11+, aiohttp, numpy, opencv-python, pyyaml. Managed
  with `uv`.
- **Frontend:** Plain ES modules, no bundler. SVG for everything visual
  (image, markers, projected curves, the magnifier loupe). Geist Mono via
  Google Fonts. No CSS framework — single bespoke stylesheet.
- **Solver:** `cv2.calibrateCamera` with conditional flag selection based on
  N (placed-point count). See `solve.py`.

## Run

```
uv run python -m ssl_calib path/to/field_photo.jpg --cam-id 0
```

Saved calibrations go to `./calibrations/<name>.yml`; the name is entered in
the UI. Override the directory with `--calibrations-dir`.

There are no tests. Verification is visual: do the cyan projected lines sit
on top of the painted field lines after a solve?

## File map

```
ssl_calib/
├── field.py        # FieldPoint, FieldLine, 17 named points, 12 lines,
│                   # PRESETS (divA, divB). Mirrors ssl-vision exactly.
├── solve.py        # solve(placed, image_w, image_h, preset, overrides) →
│                   # {rms_px, calibration, projected_lines, projected_points,
│                   #  distortion_dof, free_principal_point, n_points}
├── server.py       # aiohttp routes (/, /image, /config, /geometry,
│                   # /calibrate, /save) + argparse CLI
├── __main__.py     # python -m ssl_calib entry
├── __init__.py
└── static/
    ├── index.html  # Sidebar (field preset, calibrate/save, point list) +
    │               # canvas with HUD readouts and a magnifier loupe.
    ├── style.css   # Dark, Geist Mono, single cyan accent (#34d8ff).
    │               # Resizable sidebar via --sidebar-w CSS variable.
    └── app.js      # State machine + SVG manipulation. ~650 lines, no
                    # framework. Key state: state.placed (Map<name,[x,y]>),
                    # state.placing (name|null — pickup-and-drop mode).
```

## Key design decisions (worth preserving)

### Geometry is sourced from ssl-vision
`field.py` mirrors `ssl-vision/src/shared/util/field_default_constants.h`
(FieldConstantsRoboCup2018A/B) and `field.cpp::updateFieldLinesAndArcs`
exactly. If you touch preset values or line definitions, cross-check there.

### Parameter unlock ladder
The solver's flag selection scales with N (placed-point count). This is
deliberate — single-view K calibration is unstable, so distortion and
principal point unlock only when N supports them:

| N    | Free                                            |
|------|-------------------------------------------------|
| 4    | fx + pose only                                  |
| 5    | + k1                                            |
| 6–8  | + k2                                            |
| ≥ 9  | + cx, cy (principal point)                      |
| ≥ 10 | + fy (aspect), k3, p1, p2 (tangential) — bundled|

The wider intrinsics unlock as a single bundle at N ≥ 10. Verified
empirically: adding any subset alone (just k3, or just tangential) tends to
land in a worse local minimum than the narrow model; they only stabilize
together. The YAML schema now carries `focal_length`, `focal_length_y`,
`distortion_k1`, `distortion_k2`, `distortion_k3`, `distortion_p1`,
`distortion_p2` — downstream consumers must read all of these to reproduce
the projection exactly.

### Frontend interaction model
- **Pickup-and-drop, not drag.** Click a point name (sidebar) OR an existing
  placed marker (canvas) → enter `state.placing = name`. Cursor moves freely;
  loupe follows; next click commits at click position. Click on a different
  marker mid-pickup → commits at that marker's location (snap-to). Trackpad
  users specifically asked for this — do not regress to click-and-hold drag.
- **Magnifier loupe.** ~110px diameter, 5× zoom, follows cursor during
  placing or drop targeting. Implemented via SVG `<image>` wrapped in a
  `<g clip-path="...">` — applying clip-path directly to a transformed
  `<image>` clips in pre-transform space and visibly teleports the disc.
  Do not remove the wrapper.
- **Resizable sidebar** via `--sidebar-w` CSS variable, persisted to
  localStorage. Double-click the handle resets to 320px default.

### SVG rendering invariants
- The field image has `id="field-image"`, the loupe has `id="loupe"`. Both
  are persistent (kept across `redraw()`). Everything else is transient.
- `redraw()` preserves any child with an `id` and deletes the rest, then
  re-appends the loupe last so it always renders on top.
- `viewBox = "0 0 imgW imgH"` so SVG coordinates equal image pixel
  coordinates. `svgPointFromEvent()` does the screen→viewBox math
  accounting for `xMidYMid meet` letterboxing.

## Things that look weird but are intentional

- **`distortion_k1` / `distortion_k2` instead of standard SSL `distortion`
  scalar.** The proto schema has one radial term; this tool emits two
  because most modern setups need k2. Downstream consumers in the user's
  ecosystem expect both.
- **`flags |= cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2` at N < 5.** OpenCV
  refuses if unknowns ≥ residuals. With 4 points (8 residuals) and 9 default
  unknowns, distortion has to be frozen or the solver throws "less vars to
  optimize than residuals". UI tells the user this in the status line.
- **The `xy[0]` capture in `addPlacedMarker`'s pointerdown.** Captures the
  marker's position at the moment of the click, not at drop time — used to
  show the loupe at the marker before any cursor movement happens.

## Common future tasks

- **Add a new field point:** edit `_build_points` in `field.py`. Add a
  `FieldPoint(...)` entry; add it to the relevant `FieldLine.points` list if
  it falls on a line. The UI picks it up automatically through `/geometry`.
- **Adjust loupe size/zoom:** `LOUPE_ZOOM` and `displayR` constants in
  `app.js` (`loupeRadiusImg()`).
- **Widen the camera model:** to estimate k3 or tangential, (1) remove the
  corresponding `CALIB_FIX_*` flag in `solve.py`, (2) extend the YAML payload
  in `solve.py`'s return dict, (3) confirm the downstream consumer reads
  the new fields, (4) update the parameter ladder docs in README.

## Out of scope (don't build without asking)

- Live RTSP stream / detection-frame overlay (separate spec).
- Centre circle modelling (it projects to a complex curve; v1 ignores it).
- Multi-image calibration (chessboard intrinsic sweep). Different tool.
- Auth, multi-user, persistence. This is a local tool.

## House style

Match what's there:
- Minimalist comments explaining *why*, not *what*.
- No emojis in source files unless the user asks.
- Don't add features the user didn't request. Three similar lines is fine.
- Don't add error handling for impossible cases. Internal data is trusted.
