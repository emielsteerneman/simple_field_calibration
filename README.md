# ssl_calib

Interactive single-image camera calibration for RoboCup SSL field cameras.

Place named field points on a still photo of the field → solver recovers the
camera's focal length, principal point, radial distortion, and pose → writes
an `SSL_GeometryCameraCalibration`-compatible YAML.

## Install / run

```
uv run python -m ssl_calib path/to/field_photo.jpg --cam-id 0
```

Saved calibrations land in `./calibrations/<name>.yml` — the name is entered
in the sidebar before clicking *save yaml*. Override the directory with
`--calibrations-dir path/to/dir`.

Optional flags: `--host 127.0.0.1`, `--port 8765`.

Open the printed URL (default `http://127.0.0.1:8765`).

## Workflow

1. **Pick a field preset.** Division A / Division B / Custom. Values match
   `FieldConstantsRoboCup2018A/B` from ssl-vision.
2. **Place points.** Click a point name in the sidebar (e.g. `Top left corner`);
   a magnifier loupe follows your cursor; click on the image to drop. Repeat
   for as many points as you can identify. The 17 named points cover field
   corners, halfway markers, goal-line centres, centre mark, and the four
   corners of each penalty box.
3. **Click Calibrate.** The solver runs `cv2.calibrateCamera` with constraints
   that scale with the number of placed points (see ladder below). Projected
   field lines are drawn back onto the image as dashed cyan curves, and
   unplaced named points appear as ghost rings — click any ghost to confirm
   or refine.
4. **Refine.** Click any placed marker (or its sidebar entry) to pick it up;
   move the cursor (loupe follows); click to drop. Recalibrate. Iterate until
   the cyan projections sit on the painted field lines.
5. **Save YAML.** Output goes to the path passed via `--out`.

### Parameter unlock ladder

With N placed points (2N residuals) the solver unlocks more intrinsics as
data accumulates:

| N    | Free unknowns                                              |
|------|------------------------------------------------------------|
| 4    | `fx`, pose (6) — distortion forced to 0                    |
| 5    | `fx`, `k1`, pose                                           |
| 6–8  | `fx`, `k1`, `k2`, pose                                     |
| ≥ 9  | `fx`, `cx`, `cy`, `k1`, `k2`, pose                         |

Principal point stays frozen at `(W/2, H/2)` below N = 9 because single-view
intrinsic calibration is fragile with sparse data — letting `cx, cy` float
early lets them absorb pose error instead of capturing real optical offset.

`k3`, `p1`, `p2` are always frozen at 0; the SSL YAML format only carries
`k1, k2`.

## Output

```yaml
camera_id: 0
focal_length: ...
principal_point_x: ...
principal_point_y: ...
distortion_k1: ...
distortion_k2: ...
q0: ...   # rotation as quaternion
q1: ...
q2: ...
q3: ...
tx: ...   # translation, mm, in world frame
ty: ...
tz: ...
derived_camera_world_tx: ...   # camera position in world coordinates
derived_camera_world_ty: ...
derived_camera_world_tz: ...
pixel_image_width: ...
pixel_image_height: ...
```

World frame: origin = field centre. +X = toward the positive-half goal.
+Y = (player's) left when facing the positive-half goal. Z up.

## Scope and limitations

- **Single image only.** No live RTSP stream or detection-frame overlay.
- **Straight lines only.** The centre circle is not modelled in v1.
- **Pinhole + radial(k1, k2) camera model.** No tangential distortion, no
  fisheye. For lenses with strong tangential or higher-order radial distortion,
  intrinsics should be calibrated separately from a chessboard sequence and
  this tool used only for pose.
- **Single-view K is fundamentally fragile.** Focal length and translation
  along the view axis are partially degenerate. ~17 well-placed points
  generally give RMS < 1 px on SSL setups; if you can't get under ~2 px,
  separate intrinsic calibration is the path forward.

## Architecture

```
ssl_calib/
├── field.py        # 17 named points + 12 line definitions (mirrors ssl-vision)
├── solve.py        # cv2.calibrateCamera wrapper + bezier projection
├── server.py       # aiohttp routes
├── __main__.py     # CLI entry point
└── static/
    ├── index.html
    ├── style.css   # Dark minimalist UI, Geist Mono, single cyan accent
    └── app.js      # Point placement, loupe magnifier, pickup/drop UX
```

Frontend talks to backend via three POST endpoints:

- `POST /geometry` → 3D point and line definitions for the current preset
- `POST /calibrate` → RMS, intrinsics, extrinsics, projected bezier lines,
  projected ghost points
- `POST /save` → writes YAML to `--calibrations-dir/<name>.yml`

Field geometry values and line definitions mirror
`ssl-vision/src/shared/util/field_default_constants.h` and `field.cpp` exactly.
