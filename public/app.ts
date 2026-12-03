import { type DepthMap, type Unit, distance, formatLength, pointAt, sampleDepth, turbo } from "./geometry";

interface RunMeta {
  id: string;
  width: number;
  height: number;
  focalPx: number;
  focalSource: "exif" | "estimated";
  depthMin: number;
  depthMax: number;
  ms: number;
}

interface Point {
  x: number;
  y: number;
}

interface Measurement {
  id: number;
  a: Point;
  b: Point;
  metres: number; // uncalibrated model output
  color: string;
}

const COLORS = ["#facc15", "#22d3ee", "#f472b6", "#a3e635", "#fb923c", "#c084fc"];
const UNIT_INPUT_LABEL: Record<Unit, string> = { m: "metres", cm: "centimetres", ft: "feet" };
const UNIT_TO_METRES: Record<Unit, number> = { m: 1, cm: 0.01, ft: 0.3048 };

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const els = {
  status: $<HTMLParagraphElement>("model-status"),
  dropzone: $<HTMLLabelElement>("dropzone"),
  fileInput: $<HTMLInputElement>("file-input"),
  viewer: $<HTMLDivElement>("viewer"),
  canvas: $<HTMLCanvasElement>("canvas"),
  readout: $<HTMLDivElement>("readout"),
  busy: $<HTMLParagraphElement>("busy"),
  newPhoto: $<HTMLButtonElement>("new-photo"),
  showDepth: $<HTMLInputElement>("show-depth"),
  units: $<HTMLSelectElement>("units"),
  info: $<HTMLDivElement>("info"),
  hint: $<HTMLParagraphElement>("hint"),
  list: $<HTMLOListElement>("measurements"),
  clear: $<HTMLButtonElement>("clear"),
  calibration: $<HTMLDivElement>("calibration"),
  calibrationText: $<HTMLParagraphElement>("calibration-text"),
  resetCalibration: $<HTMLButtonElement>("reset-calibration"),
  announcer: $<HTMLParagraphElement>("announcer"),
};
const ctx = els.canvas.getContext("2d")!;

const state = {
  run: null as RunMeta | null,
  map: null as DepthMap | null,
  photo: null as HTMLImageElement | null,
  depthLayer: null as HTMLCanvasElement | null,
  measurements: [] as Measurement[],
  nextId: 1,
  pending: null as Point | null,
  cursor: null as Point | null,
  scale: 1, // calibration factor applied to every model distance
  reference: null as { id: number; metres: number } | null,
  calibratingId: null as number | null,
  unit: "m" as Unit,
};

const announce = (message: string) => {
  els.announcer.textContent = message;
};
const fmt = (rawMetres: number) => formatLength(rawMetres * state.scale, state.unit);

// ---------- model status ----------

async function pollStatus() {
  try {
    const { state: modelState, error } = await (await fetch("/api/status")).json();
    els.status.dataset.state = modelState;
    els.status.textContent =
      modelState === "ready" ? "Model ready" : modelState === "failed" ? `Model failed: ${error}` : "Loading model…";
    if (modelState === "loading") setTimeout(pollStatus, 2000);
  } catch {
    els.status.dataset.state = "failed";
    els.status.textContent = "Server unreachable";
  }
}

// ---------- upload ----------

async function handleFile(file: File) {
  els.busy.textContent = "Estimating depth… this takes a few seconds.";
  els.dropzone.hidden = true;
  try {
    const body = new FormData();
    body.append("photo", file);
    const response = await fetch("/api/depth", { method: "POST", body });
    const meta = await response.json();
    if (!response.ok) throw new Error(meta.error ?? response.statusText);

    const [photo, buffer] = await Promise.all([
      loadImage(`/api/runs/${meta.id}/image.jpg`),
      fetch(`/api/runs/${meta.id}/depth.f32`).then((r) => r.arrayBuffer()),
    ]);
    loadRun(meta as RunMeta, photo, new Float32Array(buffer));
    els.busy.textContent = "";
    announce("Depth ready. Click two points on the photo to measure.");
  } catch (error) {
    els.dropzone.hidden = state.run === null;
    els.busy.textContent = `Could not process the photo: ${(error as Error).message}`;
  }
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("image failed to load"));
    img.src = src;
  });
}

function loadRun(run: RunMeta, photo: HTMLImageElement, data: Float32Array) {
  Object.assign(state, {
    run,
    photo,
    map: { width: run.width, height: run.height, focalPx: run.focalPx, data },
    depthLayer: buildDepthLayer(run.width, run.height, data),
    measurements: [],
    pending: null,
    cursor: null,
    scale: 1,
    reference: null,
    calibratingId: null,
  });
  els.viewer.hidden = false;
  els.newPhoto.hidden = false;
  els.info.hidden = false;
  els.info.innerHTML = `
    <p>${run.width} × ${run.height} px · depth range ${run.depthMin.toFixed(1)}–${run.depthMax.toFixed(1)} m</p>
    <p>Focal length ${Math.round(run.focalPx)} px, ${run.focalSource === "exif" ? "from the photo's EXIF data" : "estimated by the model (no EXIF found)"}</p>
    <p>Inference ${(run.ms / 1000).toFixed(1)} s</p>
    <p>These are estimates. Measure something of known size, like a door, then set its true length to calibrate.</p>`;
  resizeCanvas();
  renderList();
}

/** Turbo-coloured inverse depth, stretched between the 2nd and 98th percentile so near = warm. */
function buildDepthLayer(width: number, height: number, data: Float32Array): HTMLCanvasElement {
  const inverse = new Float32Array(data.length);
  for (let i = 0; i < data.length; i++) inverse[i] = data[i] > 0 ? 1 / data[i] : 0;
  const sorted = inverse.slice().sort();
  const lo = sorted[Math.floor(sorted.length * 0.02)];
  const hi = sorted[Math.floor(sorted.length * 0.98)];
  const range = hi - lo || 1;

  const layer = document.createElement("canvas");
  layer.width = width;
  layer.height = height;
  const layerCtx = layer.getContext("2d")!;
  const image = layerCtx.createImageData(width, height);
  for (let i = 0; i < inverse.length; i++) {
    const [r, g, b] = turbo((inverse[i] - lo) / range);
    image.data.set([r, g, b, 255], i * 4);
  }
  layerCtx.putImageData(image, 0, 0);
  return layer;
}

// ---------- view transform ----------

function view() {
  const { width: cw, height: ch } = els.canvas.getBoundingClientRect();
  const run = state.run!;
  const s = Math.min(cw / run.width, ch / run.height);
  return { s, ox: (cw - run.width * s) / 2, oy: (ch - run.height * s) / 2 };
}

function toImage(clientX: number, clientY: number): Point | null {
  if (!state.run) return null;
  const rect = els.canvas.getBoundingClientRect();
  const { s, ox, oy } = view();
  const x = (clientX - rect.left - ox) / s;
  const y = (clientY - rect.top - oy) / s;
  return x >= 0 && y >= 0 && x < state.run.width && y < state.run.height ? { x, y } : null;
}

function toScreen(p: Point): Point {
  const { s, ox, oy } = view();
  return { x: ox + p.x * s, y: oy + p.y * s };
}

function resizeCanvas() {
  const rect = els.canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  els.canvas.width = Math.round(rect.width * dpr);
  els.canvas.height = Math.round(rect.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}

// ---------- measuring ----------

function measure(a: Point, b: Point): number {
  const pa = pointAt(state.map!, a.x, a.y);
  const pb = pointAt(state.map!, b.x, b.y);
  return pa && pb ? distance(pa, pb) : NaN;
}

function placePoint(p: Point) {
  if (!state.pending) {
    state.pending = p;
    announce("First point placed. Place the second point, or press Escape to cancel.");
  } else {
    const m: Measurement = {
      id: state.nextId++,
      a: state.pending,
      b: p,
      metres: measure(state.pending, p),
      color: COLORS[(state.nextId - 2) % COLORS.length],
    };
    state.measurements.push(m);
    state.pending = null;
    announce(`Measurement ${m.id}: ${fmt(m.metres)}.`);
    renderList();
  }
  draw();
}

function cancelPending() {
  if (!state.pending) return;
  state.pending = null;
  announce("Point cancelled.");
  draw();
}

// ---------- drawing ----------

function draw() {
  const { width, height } = els.canvas.getBoundingClientRect();
  ctx.clearRect(0, 0, width, height);
  if (!state.run || !state.photo) return;

  const { s, ox, oy } = view();
  const w = state.run.width * s;
  const h = state.run.height * s;
  ctx.drawImage(state.photo, ox, oy, w, h);
  if (els.showDepth.checked && state.depthLayer) {
    ctx.globalAlpha = 0.7;
    ctx.drawImage(state.depthLayer, ox, oy, w, h);
    ctx.globalAlpha = 1;
  }

  for (const m of state.measurements) drawSegment(m.a, m.b, m.color, `#${m.id}  ${fmt(m.metres)}`);
  if (state.pending) {
    const live = state.cursor ? fmt(measure(state.pending, state.cursor)) : "";
    if (state.cursor) drawSegment(state.pending, state.cursor, "#ffffff", live, true);
    else drawDot(toScreen(state.pending), "#ffffff");
  }
  if (state.cursor && document.activeElement === els.canvas) drawCrosshair(toScreen(state.cursor));
  updateReadout();
}

function drawSegment(a: Point, b: Point, color: string, label: string, dashed = false) {
  const sa = toScreen(a);
  const sb = toScreen(b);
  ctx.save();
  ctx.lineCap = "round";
  ctx.setLineDash(dashed ? [6, 6] : []);
  ctx.strokeStyle = "rgb(0 0 0 / 0.6)";
  ctx.lineWidth = 5;
  line(sa, sb);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  line(sa, sb);
  ctx.restore();
  drawDot(sa, color);
  drawDot(sb, color);
  if (label) drawLabel({ x: (sa.x + sb.x) / 2, y: (sa.y + sb.y) / 2 }, label, color);
}

function line(a: Point, b: Point) {
  ctx.beginPath();
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
  ctx.stroke();
}

function drawDot(p: Point, color: string) {
  ctx.beginPath();
  ctx.arc(p.x, p.y, 5, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#000";
  ctx.stroke();
}

function drawLabel(p: Point, text: string, color: string) {
  ctx.font = "600 13px system-ui, sans-serif";
  const padX = 6;
  const width = ctx.measureText(text).width + padX * 2;
  ctx.fillStyle = "rgb(0 0 0 / 0.8)";
  ctx.beginPath();
  ctx.roundRect(p.x - width / 2, p.y - 22, width, 20, 5);
  ctx.fill();
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, p.x, p.y - 12);
}

function drawCrosshair(p: Point) {
  ctx.save();
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 1.5;
  line({ x: p.x - 10, y: p.y }, { x: p.x + 10, y: p.y });
  line({ x: p.x, y: p.y - 10 }, { x: p.x, y: p.y + 10 });
  ctx.restore();
}

function updateReadout() {
  if (!state.cursor || !state.map) {
    els.readout.textContent = "";
    return;
  }
  const z = sampleDepth(state.map, state.cursor.x, state.cursor.y);
  els.readout.textContent = `${fmt(z)} from camera`;
  const sp = toScreen(state.cursor);
  els.readout.style.left = `${sp.x + 14}px`;
  els.readout.style.top = `${sp.y + 14}px`;
}

// ---------- side panel ----------

function renderList() {
  const hasRun = state.run !== null;
  els.hint.textContent = !hasRun
    ? "Upload a photo to start."
    : state.measurements.length === 0
      ? "Click two points on the photo to measure between them. Points can be at different depths."
      : "";
  els.hint.hidden = els.hint.textContent === "";
  els.clear.hidden = state.measurements.length === 0;

  els.list.replaceChildren(
    ...state.measurements.map((m) => {
      const item = document.createElement("li");
      item.className = "measurement";

      const swatch = document.createElement("span");
      swatch.className = "measurement__swatch";
      swatch.style.background = m.color;
      swatch.setAttribute("aria-hidden", "true");

      const length = document.createElement("span");
      length.className = "measurement__length";
      length.textContent = `#${m.id}  ${fmt(m.metres)}`;

      const remove = button("Delete", "button button--link button--danger", () => {
        state.measurements = state.measurements.filter((x) => x.id !== m.id);
        if (state.reference?.id === m.id) resetCalibration(false);
        announce(`Measurement ${m.id} deleted.`);
        renderList();
        draw();
      });
      remove.setAttribute("aria-label", `Delete measurement ${m.id}`);

      const detail = document.createElement("span");
      detail.className = "measurement__detail";
      const za = sampleDepth(state.map!, m.a.x, m.a.y);
      const zb = sampleDepth(state.map!, m.b.x, m.b.y);
      detail.textContent = `Ends at ${fmt(za)} and ${fmt(zb)} from camera${state.reference?.id === m.id ? " · reference" : ""}`;

      item.append(swatch, length, remove, detail);
      item.append(state.calibratingId === m.id ? calibrationForm(m) : calibrateButton(m));
      return item;
    }),
  );

  els.calibration.hidden = state.reference === null;
  if (state.reference) {
    els.calibrationText.textContent = `All lengths are scaled by ×${state.scale.toFixed(3)} because measurement #${state.reference.id} was set to ${formatLength(state.reference.metres, state.unit)}.`;
  }
}

function button(text: string, className: string, onClick: () => void) {
  const el = document.createElement("button");
  el.type = "button";
  el.className = className;
  el.textContent = text;
  el.addEventListener("click", onClick);
  return el;
}

function calibrateButton(m: Measurement) {
  const wrap = document.createElement("div");
  wrap.className = "measurement__actions";
  const el = button("Set true length", "button button--link", () => {
    state.calibratingId = m.id;
    renderList();
    els.list.querySelector<HTMLInputElement>(".measurement__calibrate input")?.focus();
  });
  el.setAttribute("aria-label", `Set true length for measurement ${m.id} to calibrate`);
  wrap.append(el);
  return wrap;
}

function calibrationForm(m: Measurement) {
  const form = document.createElement("form");
  form.className = "measurement__calibrate";
  const inputId = `true-length-${m.id}`;
  form.innerHTML = `<label for="${inputId}">True length (${UNIT_INPUT_LABEL[state.unit]})</label>`;
  const input = document.createElement("input");
  input.id = inputId;
  input.type = "number";
  input.min = "0";
  input.step = "any";
  input.required = true;
  input.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      state.calibratingId = null;
      renderList();
    }
  });
  form.append(input, button("Cancel", "button button--secondary", () => {
    state.calibratingId = null;
    renderList();
  }));
  const apply = document.createElement("button");
  apply.type = "submit";
  apply.className = "button";
  apply.textContent = "Apply";
  form.append(apply);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const trueMetres = Number(input.value) * UNIT_TO_METRES[state.unit];
    if (!(trueMetres > 0) || !(m.metres > 0)) return;
    state.scale = trueMetres / m.metres;
    state.reference = { id: m.id, metres: trueMetres };
    state.calibratingId = null;
    announce(`Calibrated. All lengths scaled by ${state.scale.toFixed(3)}.`);
    renderList();
    draw();
  });
  return form;
}

function resetCalibration(shouldAnnounce = true) {
  state.scale = 1;
  state.reference = null;
  if (shouldAnnounce) announce("Calibration reset.");
  renderList();
  draw();
}

// ---------- events ----------

els.fileInput.addEventListener("change", () => {
  const file = els.fileInput.files?.[0];
  if (file) handleFile(file);
  els.fileInput.value = "";
});

for (const type of ["dragenter", "dragover"] as const) {
  els.dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    els.dropzone.dataset.dragging = "";
  });
}
els.dropzone.addEventListener("dragleave", () => delete els.dropzone.dataset.dragging);
els.dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  delete els.dropzone.dataset.dragging;
  const file = event.dataTransfer?.files[0];
  if (file) handleFile(file);
});

els.newPhoto.addEventListener("click", () => els.fileInput.click());
els.showDepth.addEventListener("change", draw);
els.units.addEventListener("change", () => {
  state.unit = els.units.value as Unit;
  renderList();
  draw();
});
els.clear.addEventListener("click", () => {
  state.measurements = [];
  state.pending = null;
  resetCalibration(false);
  announce("All measurements cleared.");
});
els.resetCalibration.addEventListener("click", () => resetCalibration());

els.canvas.addEventListener("pointermove", (event) => {
  state.cursor = toImage(event.clientX, event.clientY);
  draw();
});
els.canvas.addEventListener("pointerleave", () => {
  state.cursor = null;
  draw();
});
els.canvas.addEventListener("click", (event) => {
  const p = toImage(event.clientX, event.clientY);
  if (p) placePoint(p);
});
els.canvas.addEventListener("focus", () => {
  if (state.run && !state.cursor) state.cursor = { x: state.run.width / 2, y: state.run.height / 2 };
  draw();
});
els.canvas.addEventListener("blur", draw);
els.canvas.addEventListener("keydown", (event) => {
  if (!state.run) return;
  state.cursor ??= { x: state.run.width / 2, y: state.run.height / 2 };
  const step = event.shiftKey ? 20 : 2;
  const moves: Record<string, [number, number]> = {
    ArrowLeft: [-step, 0],
    ArrowRight: [step, 0],
    ArrowUp: [0, -step],
    ArrowDown: [0, step],
  };
  if (event.key in moves) {
    const [dx, dy] = moves[event.key];
    state.cursor = {
      x: Math.min(state.run.width - 1, Math.max(0, state.cursor.x + dx)),
      y: Math.min(state.run.height - 1, Math.max(0, state.cursor.y + dy)),
    };
  } else if (event.key === "Enter" || event.key === " ") {
    placePoint(state.cursor);
  } else if (event.key === "Escape") {
    cancelPending();
  } else {
    return;
  }
  event.preventDefault();
  draw();
});

new ResizeObserver(() => state.run && resizeCanvas()).observe(els.viewer);

pollStatus();
renderList();
