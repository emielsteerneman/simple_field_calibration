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
  // Viewport in image-space units. Scroll-wheel adjusts (w, h); left-drag adjusts (x, y).
  view: { x: 0, y: 0, w: 0, h: 0 },
  pan: null,                            // active background-pointer drag: { startScreenX/Y, startViewX/Y, panning, pointerId }
};

const MIN_VIEW_FRAC = 1 / 40;  // max zoom-in: image is 40× wider than view
const PAN_THRESHOLD_PX = 4;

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
  state.view = { x: 0, y: 0, w: state.imgW, h: state.imgH };
  setCaption("cap-dims", `${state.imgW} × ${state.imgH}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  applyView();
  const imgEl = document.createElementNS(SVG_NS, "image");
  imgEl.id = "field-image";
  imgEl.setAttribute("href", "/image");
  imgEl.setAttribute("width", state.imgW);
  imgEl.setAttribute("height", state.imgH);
  svg.appendChild(imgEl);

  svg.appendChild(createLoupeGroup());

  svg.addEventListener("pointermove", (e) => {
    onSvgPointerMoveDrag(e);
    if (state.pan?.panning) return;  // suppress placing-side-effects while actively panning
    if (state.placing) {
      const [x, y] = svgPointFromEvent(e);
      showLoupeAt(x, y);
    }
  });
  svg.addEventListener("pointerup", onSvgPointerUpDrag);
  svg.addEventListener("pointercancel", onSvgPointerUpDrag);
  svg.addEventListener("pointerleave", () => { hideLoupe(); });
  svg.addEventListener("wheel", onSvgWheel, { passive: false });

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

  svg.addEventListener("pointerdown", onSvgPointerDown);
  document.addEventListener("keydown", (e) => {
    const inField = ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName);
    if (inField) return;
    if (e.key === "Escape") { cancelPlacing(); refreshAll(); }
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
  const vbW = state.view.w, vbH = state.view.h;
  const scale = Math.min(rect.width / vbW, rect.height / vbH);
  const drawnW = vbW * scale, drawnH = vbH * scale;
  const offX = (rect.width - drawnW) / 2;
  const offY = (rect.height - drawnH) / 2;
  return [
    state.view.x + (evt.clientX - rect.left - offX) / scale,
    state.view.y + (evt.clientY - rect.top - offY) / scale,
  ];
}

function applyView() {
  svg.setAttribute("viewBox", `${state.view.x} ${state.view.y} ${state.view.w} ${state.view.h}`);
}

// Screen-pixel size of one image-unit, accounting for letterboxing under preserveAspectRatio="meet".
function screenScale() {
  const rect = svg.getBoundingClientRect();
  return Math.min(rect.width / state.view.w, rect.height / state.view.h);
}

function setView(x, y, w, h) {
  const minW = state.imgW * MIN_VIEW_FRAC;
  const maxW = state.imgW;
  w = Math.max(minW, Math.min(maxW, w));
  h = w * (state.imgH / state.imgW);
  // Keep the view fully inside the image so the field always covers the canvas.
  x = Math.max(0, Math.min(state.imgW - w, x));
  y = Math.max(0, Math.min(state.imgH - h, y));
  state.view = { x, y, w, h };
  applyView();
}

function zoomAt(imgX, imgY, factor) {
  const newW = state.view.w / factor;
  const newH = state.view.h / factor;
  const fracX = (imgX - state.view.x) / state.view.w;
  const fracY = (imgY - state.view.y) / state.view.h;
  setView(imgX - fracX * newW, imgY - fracY * newH, newW, newH);
}

function onSvgWheel(evt) {
  evt.preventDefault();
  const [px, py] = svgPointFromEvent(evt);
  // Exponential zoom — equal scroll deltas produce equal multiplicative steps.
  const factor = Math.exp(-evt.deltaY * 0.0015);
  zoomAt(px, py, factor);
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

function onSvgPointerDown(evt) {
  if (evt.target.classList?.contains("point-marker")) return;
  if (evt.target.classList?.contains("ghost-marker")) return;
  if (evt.button !== 0) return;
  state.pan = {
    startScreenX: evt.clientX, startScreenY: evt.clientY,
    startViewX: state.view.x, startViewY: state.view.y,
    panning: false,
    pointerId: evt.pointerId,
  };
  try { svg.setPointerCapture(evt.pointerId); } catch {}
}

function onSvgPointerMoveDrag(evt) {
  if (!state.pan || state.pan.pointerId !== evt.pointerId) return;
  const dx = evt.clientX - state.pan.startScreenX;
  const dy = evt.clientY - state.pan.startScreenY;
  if (!state.pan.panning && Math.hypot(dx, dy) > PAN_THRESHOLD_PX) {
    state.pan.panning = true;
    svg.classList.add("panning");
    hideLoupe();
  }
  if (state.pan.panning) {
    const s = screenScale();
    setView(state.pan.startViewX - dx / s, state.pan.startViewY - dy / s, state.view.w, state.view.h);
  }
}

function onSvgPointerUpDrag(evt) {
  if (!state.pan || state.pan.pointerId !== evt.pointerId) return;
  const wasPan = state.pan.panning;
  try { svg.releasePointerCapture(evt.pointerId); } catch {}
  svg.classList.remove("panning");
  state.pan = null;
  if (wasPan) return;
  // No drag → treat as click on the background.
  if (state.placing) { commitPlacingAt(svgPointFromEvent(evt)); return; }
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
  // Use the current view (not full image) so the loupe stays ~constant on screen across zoom levels.
  const displayR = 55; // ~110px diameter on screen
  return displayR / Math.max(screenScale(), 1e-6);
}

function showLoupeAt(tx, ty) {
  const loupeR = loupeRadiusImg();
  let dx = loupeR * 1.25;
  let dy = -loupeR * 1.25;
  // flip away from view edges so the loupe never clips off-canvas
  if (tx + dx + loupeR > state.view.x + state.view.w) dx = -dx;
  if (ty + dy - loupeR < state.view.y) dy = -dy;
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
    const resp = await fetch("/calibrate", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        placed, image_w: state.imgW, image_h: state.imgH,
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
    let msg = `Solved — RMS ${data.rms_px.toFixed(2)} px (`;
    msg += k1Locked ? `k1=${data.fixed_k1.toFixed(2)}` : `k1${dof >= 1 ? "" : "=0"}`;
    msg += ", ";
    msg += k2Locked ? `k2=${data.fixed_k2.toFixed(2)}` : `k2${dof >= 2 ? "" : "=0"}`;
    msg += `, ${pp}).`;
    if (!bothLocked) {
      if (dof === 0) msg += ` Lines will appear straight — place a 5th point to unlock k1.`;
      else if (dof === 1) msg += ` Place a 6th point to unlock k2.`;
      else if (!data.free_principal_point) msg += ` Place a 9th point to free the principal point.`;
    }
    setStatus(msg, dof === 0 && !bothLocked ? "" : "ok");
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
