// SSL calibration UI — point-placement model.
//
// User places named field points (corners, centre, penalty corners).
// Lines are inferred from those points. cv2.calibrateCamera estimates the
// pose, intrinsics, and radial distortion. After a solve, every field line
// is projected back onto the image as a dashed cyan curve and every named
// point gets a "predicted" ghost marker; clicking a ghost confirms it as a
// placed point.

const SVG_NS = "http://www.w3.org/2000/svg";

const state = {
  cfg: null,
  imgW: 0, imgH: 0,
  geometry: { points: [], lines: [] }, // from /geometry
  pointsByName: new Map(),              // name -> {p, group}
  placed: new Map(),                    // name -> [px, py]
  projectedLines: [],                   // [{name, ctrl:[[x,y]x4]}]
  projectedPoints: new Map(),           // name -> [px,py]
  activePoint: null,                    // selected in sidebar/canvas
  placing: null,                        // name of the point being placed
  lastCalibration: null,
  draggingPoint: null,
  // Traced beziers for known-straight field lines. Each entry stores just the
  // two free mid-handles; endpoints follow the line's placed corner points.
  traced: new Map(),                    // lineName -> [[h1x,h1y], [h2x,h2y]]
  selectedLine: null,                   // lineName currently showing handles
  placingHandle: null,                  // { line, index } when a handle is being moved
};

const svg = document.getElementById("canvas");
const presetSel = document.getElementById("preset");
const customBox = document.getElementById("custom-fields");
const pointsBox = document.getElementById("points");
const statusEl = document.getElementById("status");
const btnCalibrate = document.getElementById("calibrate");
const btnSave = document.getElementById("save");
const saveName = document.getElementById("save-name");
const saveHintName = document.getElementById("save-hint-name");
const saveHintDir = document.getElementById("save-hint-dir");
const loadSelect = document.getElementById("load-select");
const k1Slider = document.getElementById("k1-slider");
const k1Value = document.getElementById("k1-value");
const k1Auto = document.getElementById("k1-auto");
const k1Reset = document.getElementById("k1-reset");
const k2Slider = document.getElementById("k2-slider");
const k2Value = document.getElementById("k2-value");
const k2Auto = document.getElementById("k2-auto");
const k2Reset = document.getElementById("k2-reset");
const tzInput = document.getElementById("tz-input");
const btnSearch = document.getElementById("search-distortion");

// null = auto (solver chooses); number = user-locked value
let fixedK1 = null;
let fixedK2 = null;

const NAME_RE = /^[A-Za-z0-9._-]+$/;

async function init() {
  const cfg = await (await fetch("/config")).json();
  state.cfg = cfg;
  document.title = `Surveyor — cam ${cfg.cam_id}`;
  setCaption("cap-cam", String(cfg.cam_id).padStart(2, "0"));
  saveHintDir.textContent = (cfg.calibrations_dir || "calibrations").replace(/\/?$/, "/");
  const savedName = localStorage.getItem("ssl_calib_name") || cfg.default_name || `cam${cfg.cam_id}`;
  saveName.value = savedName;
  refreshSaveHint();
  saveName.addEventListener("input", () => {
    localStorage.setItem("ssl_calib_name", saveName.value);
    refreshSaveHint();
    refreshSaveEnabled();
  });
  loadSelect.addEventListener("change", onLoadSelect);
  await refreshLoadList();
  initHighlightLines();

  const img = new Image();
  img.src = "/image";
  await new Promise((res, rej) => { img.onload = res; img.onerror = rej; });
  state.imgW = img.naturalWidth;
  state.imgH = img.naturalHeight;
  setCaption("cap-dims", `${state.imgW} × ${state.imgH}`);
  svg.setAttribute("viewBox", `0 0 ${state.imgW} ${state.imgH}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  const imgEl = document.createElementNS(SVG_NS, "image");
  imgEl.id = "field-image";
  imgEl.setAttribute("href", "/image");
  imgEl.setAttribute("width", state.imgW);
  imgEl.setAttribute("height", state.imgH);
  svg.appendChild(imgEl);

  svg.appendChild(createLoupeGroup());

  svg.addEventListener("pointermove", (e) => {
    if (state.placing || state.placingHandle) {
      const [x, y] = svgPointFromEvent(e);
      showLoupeAt(x, y);
      if (state.placingHandle) updateHandlePreview(x, y);
    }
  });
  svg.addEventListener("pointerleave", () => {
    if (!state.draggingPoint) hideLoupe();
  });

  presetSel.addEventListener("change", onPresetChange);
  for (const f of ["length", "width", "goal_width", "defense_depth", "defense_width", "penalty_mark"]) {
    document.getElementById(`cf_${f}`).addEventListener("change", onPresetChange);
  }
  btnCalibrate.addEventListener("click", onCalibrate);
  btnSave.addEventListener("click", onSave);

  let k1DebounceTimer = null;
  k1Slider.addEventListener("input", () => {
    fixedK1 = parseFloat(k1Slider.value);
    k1Value.textContent = fixedK1.toFixed(2);
    k1Auto.hidden = true;
    clearTimeout(k1DebounceTimer);
    k1DebounceTimer = setTimeout(() => { if (state.placed.size >= 4) onCalibrate(); }, 150);
  });
  k1Reset.addEventListener("click", () => {
    fixedK1 = null;
    k1Slider.value = "0";
    k1Value.textContent = "0.00";
    k1Auto.hidden = false;
    if (state.placed.size >= 4) onCalibrate();
  });

  k2Slider.addEventListener("input", () => {
    fixedK2 = parseFloat(k2Slider.value);
    k2Value.textContent = fixedK2.toFixed(2);
    k2Auto.hidden = true;
    clearTimeout(k1DebounceTimer);
    k1DebounceTimer = setTimeout(() => { if (state.placed.size >= 4) onCalibrate(); }, 150);
  });
  k2Reset.addEventListener("click", () => {
    fixedK2 = null;
    k2Slider.value = "0";
    k2Value.textContent = "0.00";
    k2Auto.hidden = false;
    if (state.placed.size >= 4) onCalibrate();
  });

  btnSearch.addEventListener("click", onSearchDistortion);

  const savedTz = localStorage.getItem("ssl_calib_tz");
  if (savedTz) tzInput.value = savedTz;
  tzInput.addEventListener("change", () => localStorage.setItem("ssl_calib_tz", tzInput.value));
  // Capture-phase: while a handle is being placed, the next click commits
  // it — regardless of which descendant element it lands on (handles and
  // bezier hit-paths normally stopPropagation, hiding the click from the
  // bubble-phase SVG handler below).
  svg.addEventListener("pointerdown", (e) => {
    if (state.placingHandle) {
      commitHandleAt(svgPointFromEvent(e));
      e.stopPropagation();
      e.preventDefault();
    }
  }, true);
  svg.addEventListener("pointerdown", onSvgPointerDown);
  document.addEventListener("keydown", (e) => {
    const inField = ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName);
    if (inField) return;
    if (e.key === "Escape") { cancelPlacing(); cancelPlacingHandle(); state.selectedLine = null; refreshAll(); }
    else if (e.key === "Enter" && !btnCalibrate.disabled) onCalibrate();
    else if (e.key === "h" && !e.repeat) setHighlightLines(true);
  });
  document.addEventListener("keyup", (e) => {
    if (e.key === "h") setHighlightLines(false);
  });
  document.getElementById("trace-banner-cancel").addEventListener("click", cancelPlacing);

  // Seed custom fields from whichever preset is currently selected
  prefillCustomFields(presetSel.value === "custom" ? "divB" : presetSel.value);

  await fetchGeometry();
}

function getOverrides() {
  if (presetSel.value !== "custom") return null;
  const o = {};
  for (const f of ["length", "width", "goal_width", "defense_depth", "defense_width", "penalty_mark"]) {
    const v = parseFloat(document.getElementById(`cf_${f}`).value);
    if (!isFinite(v)) return undefined;
    o[f] = v;
  }
  return o;
}

function prefillCustomFields(preset) {
  const spec = state.cfg?.presets?.[preset];
  if (!spec) return;
  for (const f of ["length", "width", "goal_width", "defense_depth", "defense_width", "penalty_mark"]) {
    const el = document.getElementById(`cf_${f}`);
    if (el) el.value = spec[f];
  }
}

async function onPresetChange() {
  customBox.hidden = presetSel.value !== "custom";
  if (presetSel.value !== "custom") {
    localStorage.setItem("ssl_calib_preset", presetSel.value);
    // refresh the custom-field defaults so the next switch starts from a sensible baseline
    prefillCustomFields(presetSel.value);
  }
  await fetchGeometry();
}

async function fetchGeometry() {
  const overrides = getOverrides();
  if (overrides === undefined) {
    setStatus("Fill in all custom field dimensions.", "err");
    return;
  }
  const resp = await fetch("/geometry", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ preset: presetSel.value, overrides }),
  });
  if (!resp.ok) {
    const data = await resp.json().catch(() => ({}));
    setStatus(`Geometry error: ${data.error || resp.statusText}`, "err");
    return;
  }
  state.geometry = await resp.json();
  state.pointsByName = new Map(state.geometry.points.map((p) => [p.name, p]));
  for (const name of [...state.placed.keys()]) {
    if (!state.pointsByName.has(name)) state.placed.delete(name);
  }
  refreshAll();
}

function renderSidebarPoints() {
  const total = state.geometry.points.length;
  document.getElementById("point-count").textContent = `${state.placed.size}/${total}`;
  pointsBox.innerHTML = "";
  // group by FieldPoint.group, preserving server order
  const groups = new Map();
  for (const p of state.geometry.points) {
    if (!groups.has(p.group)) groups.set(p.group, []);
    groups.get(p.group).push(p);
  }
  for (const [group, items] of groups) {
    const h = document.createElement("h3");
    h.className = "group-title";
    h.textContent = group;
    pointsBox.appendChild(h);
    const ul = document.createElement("ul");
    ul.className = "lines";
    for (const p of items) ul.appendChild(makePointLi(p));
    pointsBox.appendChild(ul);
  }
}

function makePointLi(p) {
  const placed = state.placed.has(p.name);
  const placing = state.placing === p.name;
  const active = state.activePoint === p.name;
  const li = document.createElement("li");
  li.classList.toggle("placed", placed);
  li.classList.toggle("placing", placing);
  li.classList.toggle("active", active);
  li.dataset.name = p.name;

  const name = document.createElement("span");
  name.className = "name";
  name.textContent = humanise(p.name);
  li.appendChild(name);

  const hint = document.createElement("span");
  hint.className = "row-hint";
  if (placing) hint.textContent = "";
  else if (placed) hint.textContent = "";
  else hint.textContent = "click to place →";
  li.appendChild(hint);

  if (placing) {
    const btn = document.createElement("button");
    btn.className = "btn-cancel";
    btn.textContent = "cancel";
    btn.onclick = (e) => { e.stopPropagation(); cancelPlacing(); };
    li.appendChild(btn);
  } else if (placed) {
    const btn = document.createElement("button");
    btn.textContent = "remove";
    btn.title = "remove placed point";
    btn.onclick = (e) => {
      e.stopPropagation();
      state.placed.delete(p.name);
      if (state.activePoint === p.name) state.activePoint = null;
      refreshAll();
    };
    li.appendChild(btn);
  } else {
    // empty placeholder cell so grid columns line up
    const spacer = document.createElement("span");
    li.appendChild(spacer);
  }

  li.onclick = () => {
    if (placing) { cancelPlacing(); return; }
    if (state.placing) {
      // already placing a different point — cancel that first
      cancelPlacing();
    }
    // pick up (whether already placed or not)
    startPlacing(p.name);
  };
  return li;
}

function humanise(name) {
  return name
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replace(/\b(Top|Bottom|Left|Right|Center|Halfway|Penalty|Outer|Inner|Goal|Corner|Mark|Stretch)\b/g, (m) => m.toLowerCase())
    .replace(/^./, (c) => c.toUpperCase());
}

function startPlacing(name) {
  state.placing = name;
  state.activePoint = name;
  updateTraceBanner();
  refreshAll();
}

function cancelPlacing() {
  if (!state.placing) return;
  state.placing = null;
  hideLoupe();
  updateTraceBanner();
  refreshAll();
}

function updateTraceBanner() {
  const wrap = document.getElementById("canvas-wrap");
  const placing = !!state.placing;
  wrap.classList.toggle("tracing", placing);
  if (placing) {
    document.getElementById("trace-banner-name").textContent = humanise(state.placing);
  }
}

function svgPointFromEvent(evt) {
  const rect = svg.getBoundingClientRect();
  const vbW = state.imgW, vbH = state.imgH;
  const scale = Math.min(rect.width / vbW, rect.height / vbH);
  const drawnW = vbW * scale, drawnH = vbH * scale;
  const offX = (rect.width - drawnW) / 2;
  const offY = (rect.height - drawnH) / 2;
  return [(evt.clientX - rect.left - offX) / scale, (evt.clientY - rect.top - offY) / scale];
}

function commitPlacingAt(xy) {
  if (!state.placing) return false;
  state.placed.set(state.placing, xy);
  state.activePoint = state.placing;
  state.placing = null;
  hideLoupe();
  updateTraceBanner();
  refreshAll();
  return true;
}

// ── traced field lines ────────────────────────────────────────────────────

function lineEndpoints(line) {
  const a = state.placed.get(line.points[0]);
  const b = state.placed.get(line.points[line.points.length - 1]);
  return a && b ? [a, b] : null;
}

function availableLines() {
  return state.geometry.lines.filter(lineEndpoints);
}

// Serialize traced beziers for the server: only lines the user actually moved
// handles on, expanded to the full 4-point cubic.
function tracedPayload() {
  const out = {};
  for (const line of availableLines()) {
    if (!state.traced.has(line.name)) continue;
    out[line.name] = tracedCtrl(line);
  }
  return out;
}

function pruneTraced() {
  const avail = new Set(availableLines().map((l) => l.name));
  for (const k of [...state.traced.keys()]) if (!avail.has(k)) state.traced.delete(k);
  if (state.selectedLine && !avail.has(state.selectedLine)) state.selectedLine = null;
  if (state.placingHandle && !avail.has(state.placingHandle.line)) cancelPlacingHandle();
}

function tracedCtrl(line) {
  const [P0, P3] = lineEndpoints(line);
  const handles = state.traced.get(line.name) || [
    [P0[0] + (P3[0] - P0[0]) / 3, P0[1] + (P3[1] - P0[1]) / 3],
    [P0[0] + 2 * (P3[0] - P0[0]) / 3, P0[1] + 2 * (P3[1] - P0[1]) / 3],
  ];
  return [P0, handles[0], handles[1], P3];
}

function startPlacingHandle(lineName, idx) {
  if (state.placing) cancelPlacing();
  state.placingHandle = { line: lineName, index: idx };
  state.selectedLine = lineName;
  refreshAll();
}

function updateHandlePreview(x, y) {
  if (!state.placingHandle) return;
  const line = state.geometry.lines.find((l) => l.name === state.placingHandle.line);
  if (!line || !lineEndpoints(line)) return;
  const ctrl = tracedCtrl(line);
  const handles = [ctrl[1].slice(), ctrl[2].slice()];
  handles[state.placingHandle.index] = [x, y];
  state.traced.set(line.name, handles);
  redraw();
}

function commitHandleAt(xy) {
  if (!state.placingHandle) return;
  updateHandlePreview(xy[0], xy[1]);
  state.placingHandle = null;
  hideLoupe();
  refreshAll();
}

function cancelPlacingHandle() {
  if (!state.placingHandle) return;
  state.placingHandle = null;
  hideLoupe();
  refreshAll();
}

function onSvgPointerDown(evt) {
  if (evt.target.classList?.contains("point-marker")) return;
  if (evt.target.classList?.contains("ghost-marker")) return;
  if (evt.target.classList?.contains("trace-handle")) return;
  // Clicking the bezier itself toggles selection (handled on the path element).
  if (evt.target.classList?.contains("trace-hit")) return;
  if (state.placingHandle) { commitHandleAt(svgPointFromEvent(evt)); return; }
  if (state.placing) { commitPlacingAt(svgPointFromEvent(evt)); return; }
  if (state.selectedLine) { state.selectedLine = null; refreshAll(); }
}

const LOUPE_ZOOM = 5;

function createLoupeGroup() {
  const g = document.createElementNS(SVG_NS, "g");
  g.id = "loupe";
  g.style.display = "none";
  g.style.pointerEvents = "none";

  const defs = document.createElementNS(SVG_NS, "defs");
  const clip = document.createElementNS(SVG_NS, "clipPath");
  clip.id = "loupe-clip";
  const clipCircle = document.createElementNS(SVG_NS, "circle");
  clipCircle.id = "loupe-clip-circle";
  clip.appendChild(clipCircle);
  defs.appendChild(clip);
  g.appendChild(defs);

  const bg = document.createElementNS(SVG_NS, "circle");
  bg.id = "loupe-bg";
  bg.setAttribute("fill", "#000");
  g.appendChild(bg);

  // Wrap the transformed image in a clipped group — applying clip-path directly
  // to a transformed <image> clips in the element's pre-transform space and
  // visibly shifts the disc somewhere else.
  const wrap = document.createElementNS(SVG_NS, "g");
  wrap.setAttribute("clip-path", "url(#loupe-clip)");
  const img = document.createElementNS(SVG_NS, "image");
  img.id = "loupe-img";
  img.setAttribute("href", "/image");
  img.setAttribute("width", state.imgW);
  img.setAttribute("height", state.imgH);
  img.setAttribute("preserveAspectRatio", "none");
  wrap.appendChild(img);
  g.appendChild(wrap);

  const border = document.createElementNS(SVG_NS, "circle");
  border.id = "loupe-border";
  border.setAttribute("class", "loupe-border");
  g.appendChild(border);

  const cross = document.createElementNS(SVG_NS, "path");
  cross.id = "loupe-cross";
  cross.setAttribute("class", "loupe-cross");
  g.appendChild(cross);

  const dot = document.createElementNS(SVG_NS, "circle");
  dot.id = "loupe-dot";
  dot.setAttribute("class", "loupe-dot");
  g.appendChild(dot);

  return g;
}

function loupeRadiusImg() {
  const rect = svg.getBoundingClientRect();
  const scale = Math.min(rect.width / state.imgW, rect.height / state.imgH);
  const displayR = 55; // ~110px diameter on screen
  return displayR / Math.max(scale, 1e-6);
}

function showLoupeAt(tx, ty) {
  const loupeR = loupeRadiusImg();
  let dx = loupeR * 1.25;
  let dy = -loupeR * 1.25;
  // flip away from edges so the loupe never clips off-canvas
  if (tx + dx + loupeR > state.imgW) dx = -dx;
  if (ty + dy - loupeR < 0) dy = -dy;
  const lx = tx + dx;
  const ly = ty + dy;

  document.getElementById("loupe-clip-circle").setAttribute("cx", lx);
  document.getElementById("loupe-clip-circle").setAttribute("cy", ly);
  document.getElementById("loupe-clip-circle").setAttribute("r", loupeR);

  const bg = document.getElementById("loupe-bg");
  bg.setAttribute("cx", lx); bg.setAttribute("cy", ly); bg.setAttribute("r", loupeR);

  const img = document.getElementById("loupe-img");
  img.setAttribute("transform",
    `translate(${lx - LOUPE_ZOOM * tx} ${ly - LOUPE_ZOOM * ty}) scale(${LOUPE_ZOOM})`);

  const border = document.getElementById("loupe-border");
  border.setAttribute("cx", lx); border.setAttribute("cy", ly); border.setAttribute("r", loupeR);
  border.setAttribute("stroke-width", Math.max(loupeR * 0.012, 0.6));

  const cr = loupeR * 0.95; // full-width crosshair
  const gap = loupeR * 0.08;
  const cross = document.getElementById("loupe-cross");
  cross.setAttribute("d",
    `M ${lx - cr} ${ly} L ${lx - gap} ${ly} ` +
    `M ${lx + gap} ${ly} L ${lx + cr} ${ly} ` +
    `M ${lx} ${ly - cr} L ${lx} ${ly - gap} ` +
    `M ${lx} ${ly + gap} L ${lx} ${ly + cr}`);
  cross.setAttribute("stroke-width", Math.max(loupeR * 0.01, 0.5));

  const dot = document.getElementById("loupe-dot");
  dot.setAttribute("cx", lx);
  dot.setAttribute("cy", ly);
  dot.setAttribute("r", Math.max(loupeR * 0.018, 0.8));

  const loupe = document.getElementById("loupe");
  loupe.style.display = "";
  if (svg.lastChild !== loupe) svg.appendChild(loupe);
}

function hideLoupe() {
  const loupe = document.getElementById("loupe");
  if (loupe) loupe.style.display = "none";
}

function redraw() {
  pruneTraced();

  // Strip transient children; keep persistent layers (field image, loupe — both have ids).
  for (let i = svg.childNodes.length - 1; i >= 0; i--) {
    const c = svg.childNodes[i];
    if (c.id) continue;
    svg.removeChild(c);
  }

  // 1. projected lines (under everything)
  for (const line of state.projectedLines) {
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", bezierPathD(line.ctrl));
    path.setAttribute("class", "bezier-path projected");
    svg.appendChild(path);
  }

  // 1b. user-traced beziers (above projected, below markers)
  drawTracedLines();

  // 2. predicted (ghost) markers for unplaced points
  for (const [name, xy] of state.projectedPoints) {
    if (state.placed.has(name)) continue;
    const g = document.createElementNS(SVG_NS, "circle");
    g.setAttribute("cx", xy[0]); g.setAttribute("cy", xy[1]);
    g.setAttribute("r", markerR() * 0.85);
    g.setAttribute("class", "ghost-marker");
    g.dataset.name = name;
    g.addEventListener("pointerdown", (e) => {
      e.stopPropagation();
      // If we're picking up a different point, commit it onto this ghost's spot.
      if (state.placing && state.placing !== name) {
        commitPlacingAt([xy[0], xy[1]]);
        return;
      }
      state.placed.set(name, [xy[0], xy[1]]);
      state.activePoint = name;
      renderSidebarPoints();
      redraw();
    });
    const label = document.createElementNS(SVG_NS, "title");
    label.textContent = `${humanise(name)} (predicted — click to confirm)`;
    g.appendChild(label);
    svg.appendChild(g);
  }

  // 3. placed markers (foreground)
  for (const [name, xy] of state.placed) {
    addPlacedMarker(name, xy);
  }

  // 4. loupe on top
  const loupe = document.getElementById("loupe");
  if (loupe) svg.appendChild(loupe);
}

function bezierPathD(ctrl) {
  const [a, b, c, d] = ctrl;
  return `M ${a[0]} ${a[1]} C ${b[0]} ${b[1]}, ${c[0]} ${c[1]}, ${d[0]} ${d[1]}`;
}

function drawTracedLines() {
  for (const line of availableLines()) {
    const ctrl = tracedCtrl(line);
    const selected = state.selectedLine === line.name;
    const d = bezierPathD(ctrl);

    // wide invisible hit area for easier clicking
    const hit = document.createElementNS(SVG_NS, "path");
    hit.setAttribute("d", d);
    hit.setAttribute("class", "trace-hit");
    hit.dataset.line = line.name;
    hit.addEventListener("pointerdown", (e) => {
      e.stopPropagation();
      if (state.placingHandle) { commitHandleAt(svgPointFromEvent(e)); return; }
      if (state.placing) { commitPlacingAt(svgPointFromEvent(e)); return; }
      state.selectedLine = selected ? null : line.name;
      refreshAll();
    });
    svg.appendChild(hit);

    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", d);
    path.setAttribute("class", "trace-path" + (selected ? " selected" : ""));
    svg.appendChild(path);

    if (!selected) continue;

    // tangent guides from each anchor to its handle
    const guide = document.createElementNS(SVG_NS, "path");
    guide.setAttribute("d",
      `M ${ctrl[0][0]} ${ctrl[0][1]} L ${ctrl[1][0]} ${ctrl[1][1]} ` +
      `M ${ctrl[3][0]} ${ctrl[3][1]} L ${ctrl[2][0]} ${ctrl[2][1]}`);
    guide.setAttribute("class", "trace-guide");
    svg.appendChild(guide);

    for (const idx of [0, 1]) {
      const [hx, hy] = ctrl[idx + 1];
      const placing = state.placingHandle?.line === line.name && state.placingHandle?.index === idx;
      const h = document.createElementNS(SVG_NS, "circle");
      h.setAttribute("cx", hx); h.setAttribute("cy", hy);
      h.setAttribute("r", markerR() * 0.9);
      h.setAttribute("class", "trace-handle" + (placing ? " placing" : ""));
      h.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        e.preventDefault();
        startPlacingHandle(line.name, idx);
        showLoupeAt(hx, hy);
      });
      svg.appendChild(h);
    }
  }
}

function markerR() { return Math.max(state.imgW, state.imgH) * 0.005; }

function addPlacedMarker(name, xy) {
  const active = state.activePoint === name;
  const g = document.createElementNS(SVG_NS, "g");
  g.setAttribute("class", "point-marker" + (active ? " active" : ""));
  const r = markerR();
  // halo
  if (active) {
    const halo = document.createElementNS(SVG_NS, "circle");
    halo.setAttribute("cx", xy[0]); halo.setAttribute("cy", xy[1]);
    halo.setAttribute("r", r * 2.2);
    halo.setAttribute("class", "point-halo");
    g.appendChild(halo);
  }
  // small crosshair
  const cross = document.createElementNS(SVG_NS, "path");
  const cr = r * 1.8;
  cross.setAttribute("d", `M ${xy[0]-cr} ${xy[1]} L ${xy[0]+cr} ${xy[1]} M ${xy[0]} ${xy[1]-cr} L ${xy[0]} ${xy[1]+cr}`);
  cross.setAttribute("class", "point-cross");
  g.appendChild(cross);

  const dot = document.createElementNS(SVG_NS, "circle");
  dot.setAttribute("cx", xy[0]); dot.setAttribute("cy", xy[1]);
  dot.setAttribute("r", r);
  dot.setAttribute("class", "point-dot");
  g.appendChild(dot);

  const label = document.createElementNS(SVG_NS, "title");
  label.textContent = humanise(name);
  g.appendChild(label);

  // Click to pick up (or commit, if already placing something else).
  g.addEventListener("pointerdown", (e) => {
    e.stopPropagation();
    e.preventDefault();
    const p = svgPointFromEvent(e);
    if (state.placing && state.placing !== name) {
      commitPlacingAt(p);
      return;
    }
    // pick up this point
    state.activePoint = name;
    startPlacing(name);
    showLoupeAt(p[0], p[1]);
  });
  svg.appendChild(g);
}

function setStatus(msg, kind = "") {
  statusEl.textContent = msg;
  statusEl.className = "status" + (kind ? " " + kind : "");
}

function refreshStatus() {
  if (state.placing) {
    setStatus(`Placing ${humanise(state.placing)} — click that point on the image (Esc to cancel).`);
    return;
  }
  const n = state.placed.size;
  if (n === 0) {
    setStatus("Click a point in the list to begin.");
  } else if (n < 4) {
    setStatus(`${n}/4 points placed — keep going.`);
  } else if (!state.lastCalibration) {
    setStatus(`${n} points placed. Ready to calibrate.`);
  } else {
    setStatus(`Solved — drag a marker or click a predicted ring to refine.`, "ok");
  }
}

function refreshCanvasPrompt() {
  const visible = state.placed.size === 0 && !state.placing && state.geometry.points.length > 0;
  document.getElementById("canvas-prompt").hidden = !visible;
}

function refreshAll() {
  renderSidebarPoints();
  refreshStatus();
  refreshCanvasPrompt();
  redraw();
}

function setCaption(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value;
}

async function onSearchDistortion() {
  if (state.placed.size < 4) {
    setStatus(`Need at least 4 placed points (have ${state.placed.size}).`, "err");
    return;
  }
  const overrides = getOverrides();
  if (overrides === undefined) return;
  setStatus("Full-spectrum search — 15 000 evals, ~20 s…");
  btnSearch.disabled = true;
  btnCalibrate.disabled = true;
  try {
    const placed = Object.fromEntries(state.placed);
    const tzVal = parseFloat(tzInput.value);
    const resp = await fetch("/search_distortion", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        placed, image_w: state.imgW, image_h: state.imgH,
        preset: presetSel.value, overrides,
        target_tz: isFinite(tzVal) && tzVal > 0 ? tzVal : null,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) { setStatus(`Error: ${data.error || resp.statusText}`, "err"); return; }
    fixedK1 = data.k1;
    fixedK2 = data.k2;
    k1Slider.value = data.k1;
    k1Value.textContent = data.k1.toFixed(2);
    k1Auto.hidden = true;
    k2Slider.value = data.k2;
    k2Value.textContent = data.k2.toFixed(2);
    k2Auto.hidden = true;
    await onCalibrate();
  } catch (e) {
    setStatus(`Error: ${e}`, "err");
  } finally {
    btnSearch.disabled = false;
    btnCalibrate.disabled = false;
  }
}

async function onCalibrate() {
  if (state.placed.size < 4) {
    setStatus(`Need at least 4 placed points (have ${state.placed.size}).`, "err");
    return;
  }
  const overrides = getOverrides();
  if (overrides === undefined) return;
  setStatus("Solving…");
  btnCalibrate.disabled = true;
  try {
    const placed = Object.fromEntries(state.placed);
    const traced = tracedPayload();
    const resp = await fetch("/calibrate", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        placed, traced, image_w: state.imgW, image_h: state.imgH,
        preset: presetSel.value, overrides,
        ...(fixedK1 !== null ? { fixed_k1: fixedK1 } : {}),
        ...(fixedK2 !== null ? { fixed_k2: fixedK2 } : {}),
      }),
    });
    const data = await resp.json();
    if (!resp.ok) { setStatus(`Error: ${data.error || resp.statusText}`, "err"); return; }
    state.lastCalibration = data.calibration;
    state.projectedLines = data.projected_lines;
    state.projectedPoints = new Map(Object.entries(data.projected_points));
    setCaption("cap-rms", `${data.rms_px.toFixed(2)} px`);
    setCaption("cap-f", `${data.calibration.focal_length.toFixed(1)}`);
    refreshSaveEnabled();
    refreshAll();
    const dof = data.distortion_dof;
    const pp = data.free_principal_point ? "free pp" : "fixed pp";
    const k1Locked = data.fixed_k1 !== null && data.fixed_k1 !== undefined;
    const k2Locked = data.fixed_k2 !== null && data.fixed_k2 !== undefined;
    // Mirror solved values back to sliders when in auto mode
    if (!k1Locked) {
      const v = data.calibration.distortion_k1;
      k1Slider.value = Math.max(-0.8, Math.min(0.3, v));
      k1Value.textContent = v.toFixed(2);
      k1Auto.hidden = false;
    }
    if (!k2Locked) {
      const v = data.calibration.distortion_k2;
      k2Slider.value = Math.max(-0.5, Math.min(1.0, v));
      k2Value.textContent = v.toFixed(2);
      k2Auto.hidden = false;
    }
    const bothLocked = k1Locked && k2Locked;
    let msg, msgKind;
    if (data.segment_solver) {
      const k1v = data.calibration.distortion_k1.toFixed(3);
      const k2v = data.calibration.distortion_k2.toFixed(3);
      const tz = data.calibration.derived_camera_world_tz;
      msg = `Segment solver — RMS ${data.rms_px.toFixed(2)} px · k1=${k1v} k2=${k2v} · tz=${(tz/1000).toFixed(2)} m (${data.n_lines} lines).`;
      msgKind = "ok";
    } else {
      const pp = data.free_principal_point ? "free pp" : "fixed pp";
      msg = `Solved — RMS ${data.rms_px.toFixed(2)} px (`;
      msg += k1Locked ? `k1=${data.fixed_k1.toFixed(2)}` : `k1${dof >= 1 ? "" : "=0"}`;
      msg += ", ";
      msg += k2Locked ? `k2=${data.fixed_k2.toFixed(2)}` : `k2${dof >= 2 ? "" : "=0"}`;
      msg += `, ${pp}).`;
      if (!bothLocked) {
        if (dof === 0) msg += ` Lines will appear straight — place a 5th point to unlock k1.`;
        else if (dof === 1) msg += ` Place a 6th point to unlock k2.`;
        else if (!data.free_principal_point) msg += ` Place a 9th point to free the principal point.`;
      }
      msgKind = dof === 0 && !bothLocked ? "" : "ok";
    }
    setStatus(msg, msgKind);
  } catch (e) {
    setStatus(`Error: ${e}`, "err");
  } finally {
    btnCalibrate.disabled = false;
  }
}

function refreshSaveHint() {
  const v = saveName.value.trim();
  saveHintName.textContent = v || "…";
  saveHintName.classList.toggle("placeholder", !v);
}

function refreshSaveEnabled() {
  const ok = !!state.lastCalibration && NAME_RE.test(saveName.value.trim());
  btnSave.disabled = !ok;
}

async function onSave() {
  if (!state.lastCalibration) return;
  const name = saveName.value.trim();
  if (!NAME_RE.test(name)) {
    setStatus("Invalid name — use letters, digits, dot, dash, underscore.", "err");
    return;
  }
  const overrides = getOverrides();
  if (overrides === undefined) return;
  const resp = await fetch("/save", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      name,
      calibration: state.lastCalibration,
      preset: presetSel.value,
      overrides,
      placed: Object.fromEntries(state.placed),
      traced: tracedPayload(),
    }),
  });
  const data = await resp.json();
  if (resp.ok) {
    setStatus(`Saved to ${data.path}`, "ok");
    refreshLoadList();
  } else {
    setStatus(`Save failed: ${data.error}`, "err");
  }
}

function setHighlightLines(on) {
  svg.classList.toggle("highlight-lines", on);
  const btn = document.getElementById("highlight-lines");
  if (btn) btn.setAttribute("aria-pressed", String(on));
}

function initHighlightLines() {
  const btn = document.getElementById("highlight-lines");
  if (!btn) return;
  btn.addEventListener("click", () => {
    setHighlightLines(btn.getAttribute("aria-pressed") !== "true");
  });
}

async function refreshLoadList() {
  try {
    const data = await (await fetch("/calibrations")).json();
    const names = data.calibrations || [];
    const current = loadSelect.value;
    loadSelect.innerHTML = "";
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = names.length ? "load existing…" : "load existing… (none saved)";
    loadSelect.appendChild(placeholder);
    for (const n of names) {
      const opt = document.createElement("option");
      opt.value = n; opt.textContent = n;
      loadSelect.appendChild(opt);
    }
    if (names.includes(current)) loadSelect.value = current;
  } catch (e) {
    // listing is non-critical
  }
}

async function onLoadSelect() {
  const name = loadSelect.value;
  if (!name) return;
  loadSelect.value = "";
  try {
    const resp = await fetch(`/calibrations/${encodeURIComponent(name)}`);
    if (!resp.ok) { setStatus(`Load failed: ${resp.statusText}`, "err"); return; }
    const session = await resp.json();
    presetSel.value = session.preset || "divB";
    customBox.hidden = presetSel.value !== "custom";
    if (presetSel.value === "custom" && session.overrides) {
      for (const [k, v] of Object.entries(session.overrides)) {
        const el = document.getElementById(`cf_${k}`);
        if (el) el.value = v;
      }
    } else {
      prefillCustomFields(presetSel.value === "custom" ? "divB" : presetSel.value);
    }
    await fetchGeometry();
    state.placed = new Map(Object.entries(session.placed || {}));
    // Sessions persist the full 4-point ctrl; we keep only the two free handles
    // and re-derive endpoints from placed corners on every render.
    state.traced = new Map();
    for (const [lineName, ctrl] of Object.entries(session.traced || {})) {
      if (Array.isArray(ctrl) && ctrl.length === 4) {
        state.traced.set(lineName, [ctrl[1], ctrl[2]]);
      }
    }
    saveName.value = name;
    localStorage.setItem("ssl_calib_name", name);
    refreshSaveHint();
    refreshAll();
    if (state.placed.size >= 4) {
      await onCalibrate();
    } else {
      setStatus(`Loaded "${name}" — ${state.placed.size} placed point(s).`, "ok");
    }
  } catch (e) {
    setStatus(`Load failed: ${e}`, "err");
  }
}

const savedPreset = localStorage.getItem("ssl_calib_preset");
if (savedPreset) presetSel.value = savedPreset;

initSidebarResize();

function initSidebarResize() {
  const app = document.getElementById("app");
  const resizer = document.getElementById("resizer");
  if (!app || !resizer) return;

  const cs = getComputedStyle(app);
  const min = parseFloat(cs.getPropertyValue("--sidebar-min")) || 240;
  const max = parseFloat(cs.getPropertyValue("--sidebar-max")) || 640;

  const saved = parseFloat(localStorage.getItem("ssl_calib_sidebar_w"));
  if (isFinite(saved)) app.style.setProperty("--sidebar-w", `${clamp(saved, min, max)}px`);

  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

  function apply(width) {
    const w = clamp(width, min, max);
    app.style.setProperty("--sidebar-w", `${w}px`);
    return w;
  }

  resizer.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    resizer.classList.add("dragging");
    document.body.classList.add("resizing");
    const appLeft = app.getBoundingClientRect().left;
    let finalW = parseFloat(getComputedStyle(app).getPropertyValue("--sidebar-w")) || 320;

    const move = (mv) => { finalW = apply(mv.clientX - appLeft); };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      resizer.classList.remove("dragging");
      document.body.classList.remove("resizing");
      localStorage.setItem("ssl_calib_sidebar_w", String(finalW));
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  });

  // double-click → reset to default
  resizer.addEventListener("dblclick", () => {
    app.style.removeProperty("--sidebar-w");
    localStorage.removeItem("ssl_calib_sidebar_w");
  });

  // keyboard nudge for a11y
  resizer.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const cur = parseFloat(getComputedStyle(app).getPropertyValue("--sidebar-w")) || 320;
    const step = e.shiftKey ? 32 : 8;
    const next = apply(cur + (e.key === "ArrowRight" ? step : -step));
    localStorage.setItem("ssl_calib_sidebar_w", String(next));
  });
}

init().catch((e) => setStatus(`Init failed: ${e}`, "err"));
