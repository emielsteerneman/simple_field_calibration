# ssl_calib

Two tools in one tiny repo:

1. **Calibrate.** Place named field points on a still photo of an SSL field
   → solver recovers the camera's focal length, principal point, radial
   distortion, and pose → writes an `SSL_GeometryCameraCalibration`-compatible
   YAML.
2. **Playback.** Render a recorded ssl-vision tracker log against that same
   photo as an MP4, so projected robots and the ball appear in the right
   spot on the real field.

## Install / run the calibration UI

```
uv run python -m ssl_calib path/to/field_photo.jpg --cam-id 0
```

Saved calibrations land in `./calibrations/<name>.yml` — the name is entered
in the sidebar before clicking *save yaml*. A sidecar `<name>.session.json`
is written next to it holding the preset and placed pixel coordinates so the
calibration can be reloaded into the UI for refinement. Override the
directory with `--calibrations-dir path/to/dir`.

Optional flags: `--host 127.0.0.1`, `--port 8765`. Open the printed URL
(default `http://127.0.0.1:8765`).

## Calibration workflow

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
   the cyan projections sit on the painted field lines. Toggle the
   **highlight lines** button (or hold `h`) to make the projection thick and
   solid for a quick visual check.
5. **Save YAML.** Type a name and click *save yaml*. To revisit a calibration
   later, pick it from the **load existing…** dropdown — preset + placed
   points are restored and the solve runs automatically.

### Parameter unlock ladder

With N placed points (2N residuals) the solver unlocks more intrinsics as
data accumulates:

| N    | Free unknowns                                              |
|------|------------------------------------------------------------|
| 4    | `fx`, pose (6) — distortion forced to 0                    |
| 5    | `fx`, `k1`, pose                                           |
| 6–8  | `fx`, `k1`, `k2`, pose                                     |
| ≥ 9  | `fx`, `cx`, `cy`, `k1`, `k2`, pose                         |
| ≥ 10 | + `fy`, `k3`, `p1`, `p2` (full Brown-Conrady model)        |

Principal point stays frozen at `(W/2, H/2)` below N = 9 because single-view
intrinsic calibration is fragile with sparse data — letting `cx, cy` float
early lets them absorb pose error instead of capturing real optical offset.

At N ≥ 10 the full Brown-Conrady model unlocks as a single bundle. Adding
tangential, `k3`, or free aspect ratio in isolation lands the optimizer in a
worse basin than the narrow model — they only stabilize together.

### Output YAML

```yaml
camera_id: 0
focal_length: ...      # fx
focal_length_y: ...    # fy (= fx when aspect is locked)
principal_point_x: ...
principal_point_y: ...
distortion_k1: ...
distortion_k2: ...
distortion_k3: ...
distortion_p1: ...
distortion_p2: ...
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

## Playback

Render a recorded SSL game against the calibrated photo as an MP4:

```
uv run python -m ssl_calib.playback --log path/to/match.log.gz --calib calibrations/<name>.yml --image path/to/field_photo.png --out playback.mp4
```

Reads the `ssl-go-tools` log format (`SSL_LOG_FILE` header + big-endian
framed messages, gzipped or plain), pulls `TrackerWrapperPacket` messages
(whole-field merged tracker output, not per-camera vision), projects every
robot and ball through the calibration, and pipes raw frames to `ffmpeg`
(`libx264 -preset veryfast`).

Flags:

| flag             | default       | meaning                                                                  |
|------------------|---------------|--------------------------------------------------------------------------|
| `--start`        | `0`           | ffmpeg time syntax: `42`, `42.5`, `1:23`, `1:23:45`                      |
| `--end`          | end of log    | same syntax                                                              |
| `--fps`          | `30`          | output frame rate                                                        |
| `--speed`        | `1.0`         | playback speed (`2` = 2× faster, `0.5` = slow-mo). Trims length, not fps. |
| `--scale`        | `1.0`         | resize background + intrinsics for fast previews (e.g. `0.5`)            |
| `--conf-min`     | `0.5`         | minimum tracker `visibility` (0..1) to render a robot/ball               |
| `--no-lines`     | off           | skip projecting the static field lines into the background              |
| `--preset`       | session value | override the field preset for the line overlay                          |
| `--source-uuid`  | first seen    | lock onto a specific tracker source uuid                                 |

`ffmpeg` must be on `PATH`. The output ball is drawn as a small disc with a
vertical orange spike up to the top of the frame, because at table-photo
scale a bare ball disc is easy to miss.

## Scope and limitations

- **Single image for calibration only.** No multi-image / chessboard sweep.
- **Straight lines only.** The centre circle is not modelled in v1.
- **Pinhole + full Brown-Conrady camera model.** Radial (`k1, k2, k3`) and
  tangential (`p1, p2`) distortion are all fit at N ≥ 10. No fisheye / rational
  model. For lenses with extreme distortion that the Brown-Conrady model can't
  capture, intrinsics should be calibrated separately from a chessboard
  sequence and this tool used only for pose.
- **Single-view K is fundamentally fragile.** Focal length and translation
  along the view axis are partially degenerate. ~17 well-placed points
  generally give RMS < 1 px on SSL setups; if you can't get under ~2 px,
  separate intrinsic calibration is the path forward.
- **Playback uses tracker (vision_tracker_2020) messages**, not raw vision
  detections — so the log must contain them. Logs recorded without a tracker
  running won't have robots to project.

## Architecture

```
ssl_calib/
├── field.py        # 17 named points + 12 line definitions (mirrors ssl-vision)
├── solve.py        # cv2.calibrateCamera wrapper + bezier projection
├── server.py       # aiohttp routes: /, /image, /config, /geometry,
│                   #                 /calibrate, /save, /calibrations[/{name}]
├── log_reader.py   # streams typed messages from .log.gz (ssl-go-tools format)
├── projector.py    # load calibration YAML; project(world_mm) → image pixels
├── renderer.py     # draw robots / ball / field lines on a background image
├── playback.py     # CLI: log + calibration + image → MP4 via ffmpeg
├── proto/          # vendored ssl-vision .proto files + generated _pb2 modules
├── __main__.py     # entry point for the calibration UI
└── static/
    ├── index.html
    ├── style.css   # Dark minimalist UI, Geist Mono, single cyan accent
    └── app.js      # Point placement, loupe magnifier, pickup/drop UX
```

Calibration HTTP endpoints:

- `POST /geometry` → 3D point and line definitions for the current preset
- `POST /calibrate` → RMS, intrinsics, extrinsics, projected bezier lines,
  projected ghost points
- `POST /save` → writes `<dir>/<name>.yml` + `<dir>/<name>.session.json`
- `GET /calibrations` → list of saved names (those with a session sidecar)
- `GET /calibrations/{name}` → session JSON for reloading into the UI

Field geometry values and line definitions mirror
`ssl-vision/src/shared/util/field_default_constants.h` and `field.cpp` exactly.

To regenerate the protobuf bindings (only if the vendored `.proto` files
change):

```
cd ssl_calib/proto
uv run python -m grpc_tools.protoc -I. --python_out=. messages_robocup_ssl_*.proto
```
