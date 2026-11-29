// X-ray Dataset Viewer: browse stored samples (scan, boxes, info, 3-D vehicle) and the catalogue's models.

const PAGE_SIZE = 200;
const INDEX_POLL_MS = 900;
const LABELS = {
  OCCUPANT: "Occupant",
  HIDDEN_PERSON: "Hidden person",
  WEAPON: "Weapon",
  EXPLOSIVE: "Explosive",
  HEAVY_METAL: "Lead / heavy metal",
};
const THREATS = ["HIDDEN_PERSON", "WEAPON", "EXPLOSIVE", "HEAVY_METAL"];
const FILTERS = [
  ["all", "All"],
  ["clean", "Clean"],
  ["threat", "Any threat"],
  ["HIDDEN_PERSON", "Hidden person"],
  ["WEAPON", "Weapon"],
  ["EXPLOSIVE", "Explosive"],
  ["HEAVY_METAL", "Lead"],
];
const MODES = [
  ["material", "Material"],
  ["high", "High kV"],
  ["low", "Low kV"],
];
const MATERIAL_LEGEND = [["#e8922c", "Organic"], ["#4fbf6a", "Mixed / light metal"], ["#3b6fd8", "Steel and heavier"]];
const MODE_LEGENDS = {
  material: MATERIAL_LEGEND,
  high: [["#f4f4f4", "Transparent"], ["#202020", "Dense"]],
  low: [["#f4f4f4", "Transparent"], ["#202020", "Dense"]],
};
// The input volume's layers (volumetric.input_volume.VolumeLayer): value, label, what a voxel shows.
const VOLUME_LAYERS = [
  ["transmission_both", "Top and side transmission", "The smaller of the two transmission views: bright only where both rays through a voxel are dense, at the object itself or where the rays of two other objects cross (a ghost the network has to rule out)."],
  ["transmission_top", "Top transmission", "High-energy attenuation along the top view's ray through each voxel: dense matter smears along the rays from above."],
  ["transmission_side", "Side transmission", "High-energy attenuation along the side view's ray through each voxel: dense matter smears across the vehicle."],
  ["backscatter_any", "Backscatter, strongest", "The strongest of the three backscatter views: what lies near the sides and under the roof."],
  ["backscatter_left", "Backscatter left", "Backscatter along the left view's pencil beams: what lies near the vehicle's left side."],
  ["backscatter_right", "Backscatter right", "Backscatter along the right view's pencil beams: what lies near the vehicle's right side."],
  ["backscatter_top", "Backscatter top", "Backscatter along the top view's pencil beams: what lies under the roof."],
];
const DENSITY_RAMP = ["#1c5cab", "#2a78d6", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb"]; // One hue, dark to light; the darkest step stays visible on the black stage.
const BYTE_MAX = 255;
const VOLUME_POINT_SIZE = 1.25; // Voxels: perspective points are drawn smaller than their world size.
const VOLUME_OPACITY = 0.7;
const ZONE_COLORS = {
  cargo_area: "#f59e0b",
  rear_seat_area: "#a78bfa",
  footwell: "#34d399",
  seat_surface: "#60a5fa",
  under_front_seat: "#f472b6",
  under_rear_seat: "#fb7185",
  dashboard: "#fbbf24",
  door_cavity: "#22d3ee",
  spare_wheel_well: "#a3e635",
  bumper: "#94a3b8",
  engine_bay: "#f97316",
  roof_liner: "#c084fc",
  false_floor: "#ef4444",
  luggage: "#facc15",
};
const PERSON_ICON =
  '<svg width="11" height="11" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><circle cx="12" cy="7" r="4"/><path d="M4 21c0-4.4 3.6-8 8-8s8 3.6 8 8z"/></svg>';

// ------------------------------------------------------------------ small helpers

const $ = (selector, root = document) => root.querySelector(selector);

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);

  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "html") node.innerHTML = value;
    else if (key === "style") Object.assign(node.style, value);
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }

  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }

  return node;
}

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}

function apiUrl(path, params = {}) {
  const url = new URL(path, location.origin);

  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== "") url.searchParams.set(key, value);
  }

  return url.toString();
}

async function api(path, params = {}) {
  const response = await fetch(apiUrl(path, params));
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

const pad = (id) => String(id).padStart(6, "0");
const fixed = (value, digits = 2) => (value === null || value === undefined ? "—" : Number(value).toFixed(digits));
const percent = (value, digits = 0) => `${(100 * value).toFixed(digits)} %`;
const yesNo = (value) => (value ? "yes" : "no");
const classColor = (label) => state.classColors[label] || "#9ca3af";
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

function facts(rows) {
  return el("dl", { class: "facts" }, rows.filter(Boolean).flatMap(([term, value]) => [el("dt", { text: term }), el("dd", {}, value)]));
}

function toggle(label, checked, onChange) {
  const input = el("input", { type: "checkbox", onchange: (event) => onChange(event.target.checked) });
  input.checked = checked;
  return el("label", { class: "toggle" }, input, label);
}

function segmented(options, active, onSelect, disabled = () => false) {
  return el(
    "div",
    { class: "segmented" },
    options.map(([value, label]) =>
      el("button", {
        class: value === active ? "active" : "",
        text: label,
        disabled: disabled(value),
        onclick: () => onSelect(value),
      }),
    ),
  );
}

function legend(items) {
  return el(
    "div",
    { class: "legend" },
    items.map(([color, text]) => el("span", {}, el("i", { class: "swatch", style: { background: color } }), text)),
  );
}

function card(title, body, ...headerExtras) {
  return el(
    "section",
    { class: "card" },
    el("div", { class: "card-header" }, el("h3", { text: title }), el("span", { class: "spacer" }), ...headerExtras),
    body,
  );
}

// ------------------------------------------------------------------ state

const state = {
  catalog: null,
  classColors: {},
  materialColors: {},
  splits: [],
  split: null,
  label: "all",
  type: "",
  items: [],
  total: 0,
  listToken: 0,
  loading: false,
  pollTimer: null,
  selectedId: null,
  record: null,
  view: null,
  mode: "material",
  showBoxes: true,
  showOccupants: true,
  showLabels: true,
  seeThrough: true,
  stage: null,
  sampleScene: null,
  volumeLayer: "transmission_both",
  volumeThreshold: 0.5,
  volumeMaterial: false,
  volumeBoxes: true,
  volumeScene: null,
  volumeLegend: null,
  volume: null,
};

const models = {
  kind: "vehicle",
  type: "",
  split: "",
  selected: null,
  pose: "seated",
  seed: 0,
  seeThrough: false,
  showSeats: true,
  showZones: false,
  options: { fuel: 0.5, spare: true, false_floor: false },
  scene: null,
};

// ------------------------------------------------------------------ 3-D

let THREE = null;
let OrbitControls = null;
let threeError = null;
const geometries = {};
const materialCache = new Map();

async function loadThree() {
  if (THREE) return true;
  if (threeError) return false;

  try {
    THREE = await import("three");
    ({ OrbitControls } = await import("three/addons/controls/OrbitControls.js"));
    geometries.box = new THREE.BoxGeometry(1, 1, 1);
    geometries.ellipsoid = new THREE.SphereGeometry(1, 22, 14);
    geometries.cylinder = new THREE.CylinderGeometry(1, 1, 2, 20).rotateX(Math.PI / 2);
    geometries.point = new THREE.SphereGeometry(0.035, 16, 10);
    return true;
  } catch (error) {
    threeError = error;
    return false;
  }
}

function surface(color, { opacity = 1, metal = false } = {}) {
  const key = `${color}|${opacity}|${metal}`;

  if (!materialCache.has(key)) {
    const transparent = opacity < 1;
    materialCache.set(
      key,
      new THREE.MeshStandardMaterial({
        color,
        roughness: metal ? 0.45 : 0.75,
        metalness: metal ? 0.35 : 0.0,
        transparent,
        opacity,
        depthWrite: !transparent,
      }),
    );
  }

  return materialCache.get(key);
}

const METALS = new Set(["STEEL", "ALUMINIUM", "CAST_IRON", "COPPER", "LEAD", "BRASS"]);

function solidMatrix(solid) {
  const r = solid.rotation;
  const h = solid.half;
  const k = solid.shape === "box" ? [2 * h[0], 2 * h[1], 2 * h[2]] : h;
  const c = solid.center;
  return new THREE.Matrix4().set(
    r[0][0] * k[0], r[0][1] * k[1], r[0][2] * k[2], c[0],
    r[1][0] * k[0], r[1][1] * k[1], r[1][2] * k[2], c[1],
    r[2][0] * k[0], r[2][1] * k[1], r[2][2] * k[2], c[2],
    0, 0, 0, 1,
  );
}

class Scene3D {
  constructor(container, note) {
    this.container = container;
    this.note = note;
  }

  async init() {
    if (this.renderer) return true;

    if (!(await loadThree())) {
      this.container.replaceChildren(
        el("div", {
          class: "message",
          text: "The 3-D view needs three.js from cdn.jsdelivr.net, which could not be loaded (offline?). Scans and information work without it.",
        }),
      );
      return false;
    }

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(38, 1, 0.01, 200);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.addEventListener("change", () => this.render());
    const sky = new THREE.HemisphereLight(0xffffff, 0x404858, 1.6);
    sky.position.set(0, 0, 1);
    const sun = new THREE.DirectionalLight(0xffffff, 1.8);
    sun.position.set(4, -6, 9);
    const fill = new THREE.DirectionalLight(0xffffff, 0.6);
    fill.position.set(-5, 4, 3);
    const grid = new THREE.GridHelper(16, 32, 0x3a4252, 0x232a35);
    grid.rotateX(Math.PI / 2);
    this.scene.add(sky, sun, fill, grid);
    this.content = new THREE.Group();
    this.scene.add(this.content);
    this.container.replaceChildren(this.renderer.domElement);
    if (this.note) this.container.append(el("div", { class: "overlay-note", text: this.note }));
    new ResizeObserver(() => this.resize()).observe(this.container);
    this.resize();
    return true;
  }

  resize() {
    const { clientWidth: width, clientHeight: height } = this.container;
    if (!width || !height) return;
    this.renderer.setSize(width, height);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.render();
  }

  clear() {
    for (const child of [...this.content.children]) {
      this.content.remove(child);
      if (child.userData.ownGeometry) child.geometry.dispose();
      if (child.userData.ownMaterial) child.material.dispose();
    }
  }

  addPoints(positions, colors, size) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const material = new THREE.PointsMaterial({ size, vertexColors: true, transparent: true, opacity: VOLUME_OPACITY, depthWrite: false });
    const points = new THREE.Points(geometry, material);
    points.userData.ownGeometry = true;
    points.userData.ownMaterial = true;
    this.content.add(points);
  }

  addSolids(solids, { opacity = 1, showInner = false } = {}) {
    for (const solid of solids) {
      if (solid.inner && !showInner) continue;
      const color = state.materialColors[solid.material] || "#9aa3ad";
      const glass = solid.material === "GLASS";
      const alpha = glass ? Math.min(opacity, 0.35) : solid.inner ? Math.max(opacity, 0.55) : opacity;
      const mesh = new THREE.Mesh(geometries[solid.shape], surface(color, { opacity: alpha, metal: METALS.has(solid.material) }));
      mesh.matrixAutoUpdate = false;
      mesh.matrix.copy(solidMatrix(solid));
      this.content.add(mesh);
    }
  }

  addBox(center, size, color, { opacity = 0.32 } = {}) {
    const geometry = new THREE.BoxGeometry(...size);
    const mesh = new THREE.Mesh(geometry, surface(color, { opacity }));
    mesh.position.set(...center);
    mesh.userData.ownGeometry = true;
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geometry), new THREE.LineBasicMaterial({ color }));
    edges.position.set(...center);
    edges.userData.ownGeometry = true;
    this.content.add(mesh, edges);
  }

  addWireBox(min, max, color) {
    const size = max.map((v, i) => v - min[i]);
    const center = max.map((v, i) => (v + min[i]) / 2);
    const box = new THREE.BoxGeometry(...size);
    const lines = new THREE.LineSegments(new THREE.EdgesGeometry(box), new THREE.LineBasicMaterial({ color }));
    box.dispose();
    lines.position.set(...center);
    lines.userData.ownGeometry = true;
    this.content.add(lines);
  }

  addPoint(position, color) {
    const mesh = new THREE.Mesh(geometries.point, surface(color));
    mesh.position.set(...position);
    this.content.add(mesh);
  }

  frame(min, max, keepView = false) {
    const center = new THREE.Vector3(...max.map((v, i) => (v + min[i]) / 2));
    const radius = 0.5 * Math.hypot(...max.map((v, i) => v - min[i]));
    const distance = (0.9 * radius) / Math.sin(THREE.MathUtils.degToRad(this.camera.fov / 2));

    if (!keepView || !this.framed) {
      const direction = new THREE.Vector3(-0.55, -0.85, 0.5).normalize();
      this.camera.position.copy(center).addScaledVector(direction, distance);
      this.framed = true;
    }

    this.controls.target.copy(center);
    this.controls.update();
    this.render();
  }

  render() {
    if (this.renderer) this.renderer.render(this.scene, this.camera);
  }
}

// ------------------------------------------------------------------ scan stage (zoom, pan, boxes)

class ImageStage {
  constructor(onHover, onClick) {
    this.onHover = onHover;
    this.onClick = onClick;
    this.scale = 1;
    this.tx = 0;
    this.ty = 0;
    this.width = 0;
    this.height = 0;
    this.fitted = true;
    this.img = el("img", { alt: "Scan", draggable: "false" });
    this.svg = svgEl("svg");
    this.layer = el("div", { class: "layer" }, this.img, this.svg);
    this.loading = el("div", { class: "loading", text: "Loading scan…" });
    const button = (text, title, action) => el("button", { text, title, onclick: action });
    this.root = el(
      "div",
      { class: "stage" },
      this.layer,
      this.loading,
      el(
        "div",
        { class: "zoom-controls" },
        button("−", "Zoom out", () => this.zoomCenter(1 / 1.4)),
        button("⤢", "Fit (double-click)", () => this.fit()),
        button("+", "Zoom in", () => this.zoomCenter(1.4)),
      ),
    );
    this.img.addEventListener("load", () => (this.loading.style.display = "none"));
    this.img.addEventListener("error", () => (this.loading.textContent = "Could not load this image."));
    this.root.addEventListener("wheel", (event) => this.wheel(event), { passive: false });
    this.root.addEventListener("pointerdown", (event) => this.pointerDown(event));
    this.root.addEventListener("dblclick", () => this.fit());
    new ResizeObserver(() => this.fitted && this.fit()).observe(this.root);
  }

  setImage(url, width, height) {
    const resized = width !== this.width || height !== this.height;
    this.width = width;
    this.height = height;
    this.svg.setAttribute("width", width);
    this.svg.setAttribute("height", height);
    this.svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    this.loading.style.display = "grid";
    this.loading.textContent = "Loading scan…";
    this.img.src = url;
    if (resized || this.fitted) this.fit();
  }

  fit() {
    const { clientWidth: w, clientHeight: h } = this.root;
    if (!w || !h || !this.width) return;
    this.scale = 0.98 * Math.min(w / this.width, h / this.height);
    this.tx = (w - this.width * this.scale) / 2;
    this.ty = (h - this.height * this.scale) / 2;
    this.fitted = true;
    this.apply();
  }

  zoomAt(factor, x, y) {
    const scale = clamp(this.scale * factor, 0.1, 40);
    this.tx = x - ((x - this.tx) * scale) / this.scale;
    this.ty = y - ((y - this.ty) * scale) / this.scale;
    this.scale = scale;
    this.fitted = false;
    this.apply();
  }

  zoomCenter(factor) {
    this.zoomAt(factor, this.root.clientWidth / 2, this.root.clientHeight / 2);
  }

  focus(box) {
    const [x0, y0, x1, y1] = box;
    const { clientWidth: w, clientHeight: h } = this.root;
    this.scale = clamp(0.45 * Math.min(w / Math.max(x1 - x0, 8), h / Math.max(y1 - y0, 8)), 0.1, 40);
    this.tx = w / 2 - ((x0 + x1) / 2) * this.scale;
    this.ty = h / 2 - ((y0 + y1) / 2) * this.scale;
    this.fitted = false;
    this.apply();
  }

  apply() {
    this.layer.style.transform = `translate(${this.tx}px, ${this.ty}px) scale(${this.scale})`;
    this.img.classList.toggle("pixelated", this.scale >= 2);
    this.svg.style.setProperty("--label-size", `${12 / this.scale}px`);
  }

  wheel(event) {
    event.preventDefault();
    const rect = this.root.getBoundingClientRect();
    this.zoomAt(Math.exp(-event.deltaY * 0.0015), event.clientX - rect.left, event.clientY - rect.top);
  }

  pointerDown(event) {
    if (event.button !== 0 || event.target.closest(".zoom-controls")) return;
    const start = { x: event.clientX, y: event.clientY, tx: this.tx, ty: this.ty };
    let moved = false;
    this.root.setPointerCapture(event.pointerId);
    this.root.classList.add("dragging");

    const move = (e) => {
      moved = moved || Math.hypot(e.clientX - start.x, e.clientY - start.y) > 3;
      this.tx = start.tx + e.clientX - start.x;
      this.ty = start.ty + e.clientY - start.y;
      this.fitted = false;
      this.apply();
    };

    const up = (e) => {
      this.root.removeEventListener("pointermove", move);
      this.root.removeEventListener("pointerup", up);
      this.root.classList.remove("dragging");
      const target = document.elementFromPoint(e.clientX, e.clientY);
      if (!moved && target && target.dataset && target.dataset.index !== undefined) this.onClick(Number(target.dataset.index));
    };

    this.root.addEventListener("pointermove", move);
    this.root.addEventListener("pointerup", up);
  }

  setBoxes(boxes, showLabels) {
    this.svg.replaceChildren();

    for (const { index, box, color, label, difficult } of boxes) {
      const [x0, y0, x1, y1] = box;
      const rect = svgEl("rect", {
        x: x0,
        y: y0,
        width: Math.max(x1 - x0, 1),
        height: Math.max(y1 - y0, 1),
        stroke: color,
        class: `box${difficult ? " difficult" : ""}`,
        "data-index": index,
      });
      rect.addEventListener("mouseenter", () => this.onHover(index));
      rect.addEventListener("mouseleave", () => this.onHover(null));
      this.svg.append(rect);

      if (showLabels) {
        const text = svgEl("text", { x: x0, y: y0, dy: "-0.35em", fill: color, class: "box-label" });
        text.style.fontSize = "var(--label-size)";
        text.textContent = label;
        this.svg.append(text);
      }
    }
  }

  highlight(index) {
    for (const rect of this.svg.querySelectorAll("rect")) rect.classList.toggle("hl", Number(rect.dataset.index) === index);
  }
}

// ------------------------------------------------------------------ samples tab

function renderSplitSwitch() {
  const options = state.splits.map((s) => [s.name, s.name]);
  const control = segmented(options, state.split, (name) => selectSplit(name));

  for (const [i, button] of [...control.children].entries()) {
    button.append(el("span", { class: "count", text: state.splits[i].count.toLocaleString() }));
  }

  $("#split-switch").replaceWith(Object.assign(control, { id: "split-switch" }));
}

function renderLabelChips() {
  $("#label-chips").replaceChildren(
    ...FILTERS.map(([value, text]) =>
      el(
        "button",
        { class: `chip${value === state.label ? " active" : ""}`, onclick: () => setFilter({ label: value }) },
        LABELS[value] ? el("i", { class: "dot", style: { background: classColor(value) } }) : null,
        text,
      ),
    ),
  );
}

function setFilter(change) {
  Object.assign(state, change);
  renderLabelChips();
  loadSamples(true);
}

function selectSplit(name) {
  state.split = name;
  renderSplitSwitch();
  loadSamples(true);
}

async function loadSamples(reset) {
  clearTimeout(state.pollTimer);
  const list = $("#sample-list");

  if (reset) {
    state.listToken += 1;
    state.items = [];
    state.total = 0;
    list.replaceChildren();
    list.scrollTop = 0;
  }

  const token = state.listToken;
  state.loading = true;

  try {
    const page = await api("/api/samples", {
      split: state.split,
      label: state.label,
      type: state.type,
      offset: state.items.length,
      limit: PAGE_SIZE,
    });
    if (token !== state.listToken) return;
    state.items.push(...page.items);
    state.total = page.total;
    list.append(...page.items.map(sampleRow));
    updateTypeFilter(page.vehicle_types);
    updateListMeta(page);
    markSelected();
    if (!page.ready) state.pollTimer = setTimeout(() => loadSamples(false), INDEX_POLL_MS);
  } catch (error) {
    $("#list-meta").replaceChildren(el("span", { class: "error", text: error.message }));
  } finally {
    state.loading = false;
  }
}

function updateTypeFilter(types) {
  const select = $("#type-filter");
  const known = [...select.options].map((o) => o.value).filter(Boolean);
  if (known.join() === types.join()) return;
  select.replaceChildren(el("option", { value: "", text: "All vehicle types" }), ...types.map((t) => el("option", { value: t, text: t })));
  select.value = state.type;
}

function updateListMeta(page) {
  const meta = $("#list-meta");
  const shown = `${state.items.length.toLocaleString()} of ${page.total.toLocaleString()} matching`;

  if (page.ready) {
    meta.replaceChildren(el("span", { text: shown }));
    return;
  }

  meta.replaceChildren(
    el("span", { text: `Indexing ${page.indexed.toLocaleString()} / ${page.count.toLocaleString()} samples… ${shown}` }),
    el("div", { class: "progress" }, el("div", { style: { width: `${(100 * page.indexed) / Math.max(page.count, 1)}%` } })),
  );
}

function sampleRow(item) {
  const marks = THREATS.filter((c) => item.labels[c]).map((c) =>
    el("i", { class: "dot", style: { background: classColor(c) }, title: `${LABELS[c]} × ${item.labels[c]}` }),
  );
  const occupants = item.labels.OCCUPANT || 0;
  return el(
    "div",
    { class: "list-item", dataset: { id: item.sample_id }, onclick: () => selectSample(item.sample_id) },
    el("span", { class: "id", text: `#${pad(item.sample_id)}` }),
    el("span", { class: "sub", text: `${item.vehicle_type} · ${item.model_id.split("/")[1]}` }),
    el("span", { class: "marks" }, ...marks, el("span", { html: PERSON_ICON, title: `${occupants} occupants` }), occupants),
  );
}

function markSelected() {
  for (const row of $("#sample-list").children) row.classList.toggle("selected", Number(row.dataset.id) === state.selectedId);
}

async function selectSample(id) {
  state.selectedId = id;
  markSelected();
  setHash(`samples/${state.split}/${id}`);
  const view = $("#sample-view");

  try {
    const record = await api("/api/sample", { split: state.split, id });
    if (state.selectedId !== id) return;
    state.record = record;
    renderSample();
  } catch (error) {
    view.replaceChildren(el("div", { class: "empty error", text: error.message }));
  }
}

function moveSelection(step) {
  const index = state.items.findIndex((item) => item.sample_id === state.selectedId);
  const next = state.items[clamp(index + step, 0, state.items.length - 1)];
  if (!next) return;
  selectSample(next.sample_id);
  const row = $(`#sample-list [data-id="${next.sample_id}"]`);
  if (row) row.scrollIntoView({ block: "nearest" });
}

function renderSample() {
  const record = state.record;
  const md = record.metadata;
  const views = Object.keys(record.views);
  if (!views.includes(state.view)) state.view = views[0];
  const transmission = state.view.startsWith("transmission");
  if (!transmission) state.mode = "material";

  const counts = {};
  for (const o of record.objects) counts[o.label] = (counts[o.label] || 0) + 1;

  const header = el(
    "div",
    { class: "page-header" },
    el("h2", { text: `Sample ${pad(md.sample_id)}` }),
    el("span", { class: `badge ${md.split}`, text: md.split }),
    el("span", { class: "badge", text: md.vehicle_type }),
    el("button", {
      class: "link-button",
      text: `${md.vehicle_model_id} →`,
      title: "Open this vehicle model in the Models tab",
      onclick: () => openVehicle(md.vehicle_model_id, { fuel: md.fuel_level, spare: md.spare_wheel, false_floor: md.false_floor }),
    }),
    el(
      "div",
      { class: "chips" },
      Object.entries(counts).map(([label, n]) =>
        el("span", { class: "chip" }, el("i", { class: "dot", style: { background: classColor(label) } }), `${LABELS[label] || label} × ${n}`),
      ),
    ),
  );

  state.stage = new ImageStage(
    (index) => highlightObject(index),
    (index) => focusObject(index),
  );
  const toolbar = [
    views.length > 1 ? segmented(views.map((v) => [v, v.replace("_", " ")]), state.view, (v) => ((state.view = v), renderSample())) : null,
    segmented(MODES, state.mode, (m) => ((state.mode = m), renderSample()), (m) => !transmission && m !== "material"),
    toggle("Boxes", state.showBoxes, (v) => ((state.showBoxes = v), drawBoxes())),
    toggle("Occupants", state.showOccupants, (v) => ((state.showOccupants = v), drawBoxes())),
    toggle("Labels", state.showLabels, (v) => ((state.showLabels = v), drawBoxes())),
  ];
  const scanCard = card(`Scan · ${state.view.replace("_", " ")}`, el("div", {}, state.stage.root, legend(MODE_LEGENDS[state.mode] || [])), ...toolbar);

  const sceneBox = el("div", { class: "viewer3d" });
  const sceneCard = card(
    "Vehicle model with this passage's objects (3-D)",
    sceneBox,
    toggle("See-through", state.seeThrough, (v) => ((state.seeThrough = v), drawSampleScene(true))),
  );

  const volumeBox = el("div", { class: "viewer3d" });
  state.volumeLegend = el("div", { class: "legend" });
  state.volume = null;

  $("#sample-view").replaceChildren(
    header,
    el(
      "div",
      { class: "grid" },
      el("div", { class: "stack" }, scanCard, volumeCard(volumeBox), objectsCard(record), sceneCard),
      el("div", { class: "stack" }, infoCard(record), camerasCard(record)),
    ),
  );

  const shape = record.views[state.view].shape;
  state.stage.setImage(apiUrl("/api/image", { split: md.split, id: md.sample_id, view: state.view, mode: state.mode }), shape[2], shape[1]);
  drawBoxes();
  state.volumeScene = new Scene3D(volumeBox, "The five views in the detector's 5 cm voxel grid; drag to orbit, scroll to zoom");
  loadVolume();
  state.sampleScene = new Scene3D(sceneBox, "Catalogue model with this passage's fuel, spare wheel and false floor; drag to orbit, scroll to zoom");
  drawSampleScene(false);
}

// ------------------------------------------------------------------ the detector's 3-D input

function volumeCard(volumeBox) {
  const layers = el(
    "select",
    { title: "What each voxel shows", onchange: (event) => ((state.volumeLayer = event.target.value), loadVolume()) },
    VOLUME_LAYERS.map(([value, label]) => el("option", { value, text: label, selected: value === state.volumeLayer })),
  );
  const thresholdLabel = el("span", { class: "toggle", text: `Above ${percent(state.volumeThreshold)}` });
  const threshold = el("input", {
    type: "range",
    min: 0.05,
    max: 0.95,
    step: 0.05,
    value: state.volumeThreshold,
    title: "Show voxels above this share of the layer's strongest signal",
    oninput: (event) => {
      state.volumeThreshold = Number(event.target.value);
      thresholdLabel.textContent = `Above ${percent(state.volumeThreshold)}`;
      drawVolume(true);
    },
  });
  return card(
    "What the 3-D detector receives",
    el("div", {}, volumeBox, state.volumeLegend),
    layers,
    thresholdLabel,
    threshold,
    toggle("Material colour", state.volumeMaterial, (value) => ((state.volumeMaterial = value), drawVolume(true))),
    toggle("Boxes", state.volumeBoxes, (value) => ((state.volumeBoxes = value), drawVolume(true))),
  );
}

async function loadVolume() {
  const scene = state.volumeScene;
  const record = state.record;
  const layer = state.volumeLayer;
  const md = record.metadata;
  if (!(await scene.init())) return;
  const note = el("div", { class: "message", text: "Projecting the five views into the voxel grid…" });
  scene.container.querySelectorAll(".message").forEach((node) => node.remove());
  scene.container.append(note);

  try {
    const payload = await api("/api/volume", { split: md.split, id: md.sample_id, layer });
    if (state.record !== record || state.volumeScene !== scene || state.volumeLayer !== layer) return;
    note.remove();
    state.volume = {
      record,
      shape: payload.shape,
      voxel: payload.voxel_m,
      minimum: payload.minimum_m,
      values: decodeBytes(payload.values),
      material: payload.material ? decodeBytes(payload.material) : null,
    };
    drawVolume(state.volumeScene.framed);
  } catch (error) {
    note.className = "message error";
    note.textContent = error.message;
  }
}

function decodeBytes(base64) {
  return Uint8Array.from(atob(base64), (character) => character.charCodeAt(0));
}

function rampColor(stops, t, target) {
  const x = clamp(t, 0, 1) * (stops.length - 1);
  const i = Math.min(Math.floor(x), stops.length - 2);
  return target.copy(stops[i]).lerp(stops[i + 1], x - i);
}

function drawVolume(keepView) {
  const scene = state.volumeScene;
  const volume = state.volume;
  if (!scene || !scene.renderer || !volume || volume.record !== state.record) return;
  const [nx, ny, nz] = volume.shape;
  const [x0, y0, z0] = volume.minimum;
  const d = volume.voxel;
  const cut = Math.round(state.volumeThreshold * BYTE_MAX);
  const byMaterial = state.volumeMaterial && volume.material !== null;
  const stops = (byMaterial ? MATERIAL_LEGEND.map(([color]) => color) : DENSITY_RAMP).map((color) => new THREE.Color(color));
  const color = new THREE.Color();
  const positions = [];
  const colors = [];
  let index = 0;

  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < ny; j++) {
      for (let k = 0; k < nz; k++, index++) {
        const value = volume.values[index];
        if (value < cut) continue;
        positions.push(x0 + (i + 0.5) * d, y0 + (j + 0.5) * d, z0 + (k + 0.5) * d);
        rampColor(stops, byMaterial ? volume.material[index] / BYTE_MAX : (value - cut) / Math.max(BYTE_MAX - cut, 1), color);
        colors.push(color.r, color.g, color.b);
      }
    }
  }

  scene.clear();
  scene.addPoints(new Float32Array(positions), new Float32Array(colors), VOLUME_POINT_SIZE * d);

  if (state.volumeBoxes) {
    for (const o of state.record.objects) {
      scene.addWireBox(o.center_m.map((c, a) => c - o.size_m[a] / 2), o.center_m.map((c, a) => c + o.size_m[a] / 2), classColor(o.label));
    }
  }

  const maximum = [x0 + nx * d, y0 + ny * d, z0 + nz * d];
  scene.frame(volume.minimum, maximum, keepView);
  renderVolumeLegend(positions.length / 3, byMaterial);
}

function renderVolumeLegend(count, byMaterial) {
  const description = (VOLUME_LAYERS.find(([value]) => value === state.volumeLayer) || [])[2];
  const ramp = el(
    "span",
    {},
    el("i", { class: "ramp", style: { background: `linear-gradient(90deg, ${DENSITY_RAMP.join(", ")})` } }),
    "weaker to stronger",
  );
  const swatches = MATERIAL_LEGEND.map(([color, text]) => el("span", {}, el("i", { class: "swatch", style: { background: color } }), text));
  const materialNote = el("span", {
    class: "legend-note",
    text: "Material comes from the dual-energy ratio of the rays through each voxel, as in the 2-D material view. Where those rays are nearly opaque the ratio means little, and the 2-D view draws such pixels dark.",
  });
  state.volumeLegend.replaceChildren(
    ...(byMaterial ? swatches : [ramp]),
    el("span", { text: `${count.toLocaleString()} voxels shown` }),
    el("span", { class: "legend-note", text: description }),
    ...(byMaterial ? [materialNote] : []),
  );
}

function drawBoxes() {
  const boxes = state.record.objects
    .map((o, index) => ({ o, index }))
    .filter(({ o }) => o.boxes[state.view] && (state.showOccupants || o.label !== "OCCUPANT"))
    .map(({ o, index }) => ({
      index,
      box: o.boxes[state.view].box,
      color: classColor(o.label),
      label: LABELS[o.label] || o.label,
      difficult: o.boxes[state.view].difficult,
    }));
  state.stage.setBoxes(state.showBoxes ? boxes : [], state.showLabels);
}

function highlightObject(index) {
  state.stage.highlight(index);
  for (const row of document.querySelectorAll("#objects-table tbody tr")) row.classList.toggle("hl", Number(row.dataset.index) === index);
}

function focusObject(index) {
  const box = state.record.objects[index].boxes[state.view];
  if (box) state.stage.focus(box.box);
}

function objectsCard(record) {
  const rows = record.objects.map((o, index) => {
    const box = o.boxes[state.view];
    const size = o.size_m.map((v) => Math.round(100 * v)).join(" × ");
    return el(
      "tr",
      {
        dataset: { index },
        onmouseenter: () => highlightObject(index),
        onmouseleave: () => highlightObject(null),
        onclick: () => focusObject(index),
        title: box ? "Click to zoom to the box" : "Not in this view",
      },
      el("td", {}, el("i", { class: "dot", style: { background: classColor(o.label) } }), " ", LABELS[o.label] || o.label),
      el("td", { text: o.kind.replaceAll("_", " ") }),
      el("td", { text: o.zone ? o.zone.replaceAll("_", " ") : "—" }),
      el("td", { text: o.asset_id }),
      el("td", { text: box ? percent(box.visibility) : "—" }),
      el("td", { text: box && box.difficult ? "yes" : "" }),
      el("td", { text: size }),
      el("td", { text: o.center_m.map((v) => fixed(v)).join(", ") }),
    );
  });
  const table = el(
    "table",
    { class: "data", id: "objects-table" },
    el("thead", {}, el("tr", {}, ["Class", "Kind", "Zone", "Asset", "Visible", "Difficult", "Size (cm)", "Centre x, y, z (m)"].map((t) => el("th", { text: t })))),
    el("tbody", {}, rows),
  );
  return card(`Labelled objects (${record.objects.length})`, el("div", { class: "table-wrap" }, table));
}

function infoCard(record) {
  const md = record.metadata;
  const kv = Object.entries(md.kv_offsets || {}).map(([v, o]) => `${v.replace("transmission_", "")} ${o >= 0 ? "+" : ""}${(100 * o).toFixed(1)} %`);
  const views = Object.entries(record.views).map(([name, v]) => [name.replace("_", " "), `${v.shape[2]} × ${v.shape[1]} px · ${(1000 * v.column_pitch_m).toFixed(1)} mm columns`]);
  return card(
    "Passage",
    el(
      "div",
      { class: "card-body" },
      el("div", { class: "facts-title", text: "Vehicle" }),
      facts([
        ["Model", md.vehicle_model_id],
        ["Type", md.vehicle_type],
        ["Powertrain", md.powertrain],
        ["Length", `${fixed(md.vehicle_length_m)} m`],
        ["Fuel", percent(md.fuel_level)],
        ["Spare wheel", yesNo(md.spare_wheel)],
        ["False floor", yesNo(md.false_floor)],
        ["Plate", md.license_plate || "—"],
      ]),
      el("div", { class: "facts-title", text: "Scan conditions" }),
      facts([
        ["Speed", `${fixed(md.speed_kmh, 1)} km/h`],
        ["Speed error", percent(md.speed_bias, 2)],
        ["Lateral offset", `${fixed(100 * md.lateral_offset_m, 1)} cm (sensor ${fixed(100 * md.measured_lateral_offset_m, 1)} cm)`],
        ["Tube voltage drift", kv.join(", ") || "—"],
        ["Seed", md.seed.join(", ")],
      ]),
      el("div", { class: "facts-title", text: "Views" }),
      facts(views),
    ),
  );
}

function camerasCard(record) {
  if (!record.cameras) return null;
  const md = record.metadata;
  const positions = Object.keys(record.cameras.persons || {});
  return card(
    "Stop cameras",
    el(
      "div",
      { class: "card-body cameras" },
      positions.map((p) =>
        el("figure", {}, el("img", { src: apiUrl("/api/camera", { split: md.split, id: md.sample_id, position: p }), alt: `${p} camera`, loading: "lazy" }), el("figcaption", { text: p })),
      ),
    ),
  );
}

async function drawSampleScene(keepView) {
  const scene = state.sampleScene;
  const record = state.record;
  const md = record.metadata;
  if (!(await scene.init())) return;

  try {
    const vehicle = await api("/api/vehicle", { model: md.vehicle_model_id, fuel: md.fuel_level, spare: md.spare_wheel, false_floor: md.false_floor });
    if (state.record !== record || state.sampleScene !== scene) return;
    scene.clear();
    scene.addSolids(vehicle.solids, { opacity: state.seeThrough ? 0.16 : 1 });
    for (const o of record.objects) scene.addBox(o.center_m, o.size_m, classColor(o.label), { opacity: state.seeThrough ? 0.4 : 0.55 });
    scene.frame(vehicle.bounds[0], vehicle.bounds[1], keepView);
  } catch (error) {
    scene.container.append(el("div", { class: "message error", text: error.message }));
  }
}

// ------------------------------------------------------------------ models tab

function renderModelFilters() {
  const types = [...new Set(state.catalog.vehicles.map((v) => v.type))];
  $("#model-type").replaceChildren(el("option", { value: "", text: "All types" }), ...types.map((t) => el("option", { value: t, text: t })));
  $("#model-type").value = models.type;
  $("#model-type").disabled = models.kind !== "vehicle";
  for (const button of $("#model-kind").children) button.classList.toggle("active", button.dataset.kind === models.kind);
}

function renderModelList() {
  const list = $("#model-list");
  const vehicles = models.kind === "vehicle";
  const items = (vehicles ? state.catalog.vehicles : state.catalog.humans).filter(
    (m) => (!models.split || m.split === models.split) && (!vehicles || !models.type || m.type === models.type),
  );
  list.replaceChildren(...items.map((m) => (vehicles ? vehicleRow(m) : humanRow(m))));
  const children = state.catalog.humans.filter((h) => items.includes(h) && h.is_child).length;
  $("#model-meta").textContent = vehicles
    ? `${items.length} vehicle models`
    : `${items.length} bodies · ${children} children · ${items.length - children} adults`;
  markModelSelected();
}

function vehicleRow(m) {
  return el(
    "div",
    { class: "list-item", dataset: { key: m.model_id }, onclick: () => openVehicle(m.model_id) },
    el("span", { class: "id", text: m.model_id.replace("vehicle_", "") }),
    el("span", { class: "sub", text: `${fixed(m.length)} × ${fixed(m.width)} × ${fixed(m.height)} m · ${m.powertrain}${m.seat_rows === 3 ? " · 7 seats" : ""}` }),
    el("span", { class: `badge ${m.split}`, text: m.split }),
  );
}

function humanRow(h) {
  return el(
    "div",
    { class: "list-item", dataset: { key: `human/${h.variant}` }, onclick: () => openHuman(h.variant) },
    el("span", { class: "id", text: h.asset_id }),
    el("span", { class: "sub", text: `${h.is_child ? "child" : "adult"} ${h.sex} · ${fixed(h.stature)} m · girth ${fixed(h.girth)}` }),
    el("span", { class: `badge ${h.split}`, text: h.split }),
  );
}

function markModelSelected() {
  for (const row of $("#model-list").children) row.classList.toggle("selected", row.dataset.key === models.selected);
}

function showTab(name) {
  for (const button of document.querySelectorAll(".tabs button")) button.classList.toggle("active", button.dataset.tab === name);
  for (const tab of document.querySelectorAll(".tab")) tab.classList.toggle("active", tab.id === `tab-${name}`);
}

async function openVehicle(modelId, options) {
  showTab("models");
  if (options) models.options = { ...options };

  if (models.kind !== "vehicle") {
    models.kind = "vehicle";
    renderModelFilters();
    renderModelList();
  }

  models.selected = modelId;
  markModelSelected();
  setHash(`models/vehicle/${modelId}`);
  const row = $(`#model-list [data-key="${modelId}"]`);
  if (row) row.scrollIntoView({ block: "nearest" });
  await renderVehicle();
}

async function renderVehicle(keepView = false) {
  const modelId = models.selected;
  const o = models.options;
  const vehicle = await api("/api/vehicle", { model: modelId, fuel: o.fuel, spare: o.spare, false_floor: o.false_floor });
  if (models.selected !== modelId) return;
  const m = vehicle.model;
  const view = $("#model-view");

  if (!keepView || !models.scene || !view.contains(models.scene.container)) {
    const box = el("div", { class: "viewer3d tall" });
    const zoneLegend = Object.entries(ZONE_COLORS).map(([kind, color]) => [color, kind.replaceAll("_", " ")]);
    view.replaceChildren(
      el(
        "div",
        { class: "page-header" },
        el("h2", { text: modelId }),
        el("span", { class: `badge ${vehicle.split}`, text: vehicle.split }),
        el("span", { class: "badge", text: m.vehicle_type }),
        el("span", { class: "badge", text: m.powertrain }),
      ),
      el(
        "div",
        { class: "grid" },
        el(
          "div",
          { class: "stack" },
          card(
            "Model (3-D)",
            el("div", {}, box, models.showZones ? legend(zoneLegend) : null),
            toggle("See-through", models.seeThrough, (v) => ((models.seeThrough = v), renderVehicle(true))),
            toggle("Seats", models.showSeats, (v) => ((models.showSeats = v), renderVehicle(true))),
            toggle("Zones", models.showZones, (v) => ((models.showZones = v), renderVehicle(false))),
          ),
          seatsCard(vehicle),
        ),
        el("div", { class: "stack" }, vehicleFactsCard(vehicle)),
      ),
    );
    models.scene = new Scene3D(box, "Seats: hip points (driver highlighted). Drag to orbit, scroll to zoom, right-drag to pan");
  }

  const scene = models.scene;
  if (!(await scene.init())) return;
  scene.clear();
  scene.addSolids(vehicle.solids, { opacity: models.seeThrough ? 0.16 : 1, showInner: models.seeThrough });

  if (models.showSeats) {
    for (const seat of vehicle.seats) scene.addPoint(seat.h_point, seat.is_driver ? "#f43f5e" : "#38bdf8");
  }

  if (models.showZones) {
    for (const zone of vehicle.zones) scene.addWireBox(zone.min, zone.max, ZONE_COLORS[zone.kind] || "#ffffff");
  }

  scene.frame(vehicle.bounds[0], vehicle.bounds[1], keepView);
}

function vehicleFactsCard(vehicle) {
  const m = vehicle.model;
  const o = vehicle.options;
  const fuel = el("input", { type: "range", min: 0, max: 1, step: 0.05, value: o.fuel_level, oninput: (e) => (fuelLabel.textContent = percent(Number(e.target.value))), onchange: (e) => ((models.options.fuel = Number(e.target.value)), renderVehicle(true)) });
  const fuelLabel = el("span", { text: percent(o.fuel_level) });
  return card(
    "Dimensions and options",
    el(
      "div",
      { class: "card-body" },
      el("div", { class: "facts-title", text: "Body" }),
      facts([
        ["Length", `${fixed(m.length, 3)} m`],
        ["Width", `${fixed(m.width, 3)} m`],
        ["Height", `${fixed(m.height, 3)} m`],
        ["Wheelbase", `${fixed(m.wheelbase, 3)} m`],
        ["Overhangs", `front ${fixed(m.front_overhang)} m · rear ${fixed(m.rear_overhang)} m`],
        ["Ground clearance", `${fixed(100 * m.ground_clearance, 1)} cm`],
        ["Wheel radius", `${fixed(100 * m.wheel_radius, 1)} cm · tyre ${fixed(1000 * m.tire_width, 0)} mm`],
        ["Belt line", `${fixed(m.belt_height)} m`],
        ["Hood edge", `${fixed(m.hood_height)} m`],
        ["Body panels", `${fixed(1000 * m.body_gauge, 2)} mm steel`],
        ["Engine block", m.engine_block.toLowerCase().replace("_", " ")],
      ]),
      el("div", { class: "facts-title", text: "Seating" }),
      facts([
        ["Rows", m.seat_rows],
        ["Rear bench", `${m.rear_bench_seats} seats`],
        ["Hip point above floor", `${fixed(100 * m.h_point_rise, 1)} cm (front)`],
        ["Backrest angle", `${fixed((180 / Math.PI) * m.backrest_angle_rad, 1)}°`],
      ]),
      el("div", { class: "facts-title", text: "Options (as in a passage)" }),
      facts([
        ["Fuel", el("span", { class: "row", style: { alignItems: "center" } }, fuel, fuelLabel)],
        ["Spare wheel", toggle("", o.spare_wheel, (v) => ((models.options.spare = v), renderVehicle(true)))],
        ["False floor", toggle("", o.false_floor, (v) => ((models.options.false_floor = v), renderVehicle(true)))],
      ]),
      el("div", { class: "facts-title", text: "Geometry" }),
      facts([
        ["Solids", vehicle.solids.length],
        ["Zones", vehicle.zones.length],
      ]),
    ),
  );
}

function seatsCard(vehicle) {
  const floor = (s) => fixed(100 * (s.h_point[2] - s.floor_z), 1);
  const table = el(
    "table",
    { class: "data" },
    el("thead", {}, el("tr", {}, ["Seat", "Row", "Hip point x, y, z (m)", "Hip above footwell (cm)"].map((t) => el("th", { text: t })))),
    el(
      "tbody",
      {},
      vehicle.seats.map((s) =>
        el("tr", {}, el("td", { text: `${s.position.replace("_", " ")}${s.is_driver ? " (driver)" : ""}` }), el("td", { text: s.row }), el("td", { text: s.h_point.map((v) => fixed(v)).join(", ") }), el("td", { text: floor(s) })),
      ),
    ),
  );
  return card(`Seats (${vehicle.seats.length})`, el("div", { class: "table-wrap" }, table));
}

async function openHuman(variant) {
  showTab("models");

  if (models.kind !== "human") {
    models.kind = "human";
    renderModelFilters();
    renderModelList();
  }

  models.selected = `human/${variant}`;
  markModelSelected();
  setHash(`models/human/${variant}`);
  await renderHuman(variant, false);
}

async function renderHuman(variant, keepView) {
  const human = await api("/api/human", { variant, pose: models.pose, seed: models.seed });
  if (models.selected !== `human/${variant}`) return;
  const view = $("#model-view");

  if (!keepView || !models.scene || !view.contains(models.scene.container)) {
    const box = el("div", { class: "viewer3d tall" });
    view.replaceChildren(
      el("div", { class: "page-header" }, el("h2", { id: "human-title" }), el("span", { class: `badge ${human.split}`, text: human.split })),
      el(
        "div",
        { class: "grid" },
        el(
          "div",
          { class: "stack" },
          card(
            "Body (3-D)",
            box,
            segmented(state.catalog.poses.map((p) => [p, p]), models.pose, (p) => ((models.pose = p), renderHuman(variant, false))),
            el("button", { class: "chip", text: "New pose variation", onclick: () => ((models.seed += 1), renderHuman(variant, true)) }),
            toggle("See-through", models.seeThrough, (v) => ((models.seeThrough = v), renderHuman(variant, true))),
          ),
        ),
        el("div", { class: "stack", id: "human-facts" }),
      ),
    );
    models.scene = new Scene3D(box, "Tissue, lungs and bones (see-through). Drag to orbit, scroll to zoom");
  }

  $("#human-title").textContent = `${human.asset_id} · ${human.shape.is_child ? "child" : "adult"}`;
  const angles = human.angles.map(([label, value, unit]) => [label, unit === "°" ? `${fixed(value, 1)}°` : `${fixed(value, 1)} ${unit}`]);
  $("#human-facts").replaceChildren(
    card(
      "Body and pose",
      el(
        "div",
        { class: "card-body" },
        el("div", { class: "facts-title", text: "Body" }),
        facts([
          ["Stature", `${fixed(human.shape.stature)} m`],
          ["Sex", human.shape.sex],
          ["Child", yesNo(human.shape.is_child)],
          ["Sitting height", `${fixed(human.shape.sitting_ratio * human.shape.stature)} m (${fixed(100 * human.shape.sitting_ratio, 1)} % of stature)`],
          ["Girth · belly", `${fixed(human.shape.girth)} · ${fixed(human.shape.abdomen)}`],
          ["Shoulders · hips", `${fixed(human.shape.shoulder_breadth)} · ${fixed(human.shape.hip_breadth)}`],
          ["Solids", human.solids.length],
        ]),
        el("div", { class: "facts-title", text: `Pose: ${human.pose} (variation ${human.seed})` }),
        facts(angles),
        el("p", { class: "note", text: "Limb angles are measured from straight down, forward positive; the trunk from vertical (negative: reclined). Each arm and leg varies on its own." }),
      ),
    ),
  );

  const scene = models.scene;
  if (!(await scene.init())) return;
  scene.clear();
  scene.addSolids(human.solids, { opacity: models.seeThrough ? 0.25 : 1, showInner: models.seeThrough });
  const corners = human.solids.flatMap((s) => {
    const r = Math.max(...s.half);
    return [s.center.map((c) => c - r), s.center.map((c) => c + r)];
  });
  const min = [0, 1, 2].map((i) => Math.min(...corners.map((c) => c[i])));
  const max = [0, 1, 2].map((i) => Math.max(...corners.map((c) => c[i])));
  scene.frame(min, max, keepView);
}

// ------------------------------------------------------------------ routing, theme, start

function setHash(path) {
  history.replaceState(null, "", `#/${path}`);
}

async function route() {
  const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);

  if (parts[0] === "models" && parts[1] === "vehicle" && parts.length >= 4) {
    await openVehicle(`${parts[2]}/${parts[3]}`);
    return;
  }

  if (parts[0] === "models" && parts[1] === "human" && parts[2]) {
    await openHuman(Number(parts[2]));
    return;
  }

  if (parts[0] === "samples" && state.splits.some((s) => s.name === parts[1])) {
    state.split = parts[1];
    renderSplitSwitch();
    await loadSamples(true);
    if (parts[2] !== undefined) await selectSample(Number(parts[2]));
  }
}

function setupTheme() {
  const root = document.documentElement;

  try {
    const saved = localStorage.getItem("xray-viewer-theme");
    if (saved) root.dataset.theme = saved;
  } catch {
    // Storage may be unavailable (private window); the system theme applies.
  }

  $("#theme-toggle").addEventListener("click", () => {
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";

    try {
      localStorage.setItem("xray-viewer-theme", root.dataset.theme);
    } catch {
      // Not remembered; the toggle still works for this page.
    }
  });
}

function setupEvents() {
  for (const button of document.querySelectorAll(".tabs button")) button.addEventListener("click", () => showTab(button.dataset.tab));
  $("#type-filter").addEventListener("change", (e) => setFilter({ type: e.target.value }));
  $("#goto-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const id = Number($("#goto-input").value);
    if (Number.isFinite(id)) selectSample(id);
  });
  $("#sample-list").addEventListener("scroll", (e) => {
    const list = e.target;
    const nearEnd = list.scrollTop + list.clientHeight > list.scrollHeight - 400;
    if (nearEnd && !state.loading && state.items.length < state.total) loadSamples(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.target.closest && e.target.closest("input, select, textarea")) return;
    if (!$("#tab-samples").classList.contains("active")) return;
    if (e.key === "ArrowDown" || e.key === "j") (e.preventDefault(), moveSelection(1));
    if (e.key === "ArrowUp" || e.key === "k") (e.preventDefault(), moveSelection(-1));
  });
  for (const button of $("#model-kind").children) {
    button.addEventListener("click", () => {
      models.kind = button.dataset.kind;
      renderModelFilters();
      renderModelList();
    });
  }
  window.addEventListener("hashchange", () => route());
  $("#model-type").addEventListener("change", (e) => ((models.type = e.target.value), renderModelList()));
  $("#model-split").addEventListener("change", (e) => ((models.split = e.target.value), renderModelList()));
}

async function start() {
  setupTheme();
  setupEvents();

  try {
    [state.catalog, state.splits] = await Promise.all([api("/api/catalog"), api("/api/splits")]);
  } catch (error) {
    $("#sample-view").replaceChildren(el("div", { class: "empty error", text: `Could not reach the viewer server: ${error.message}` }));
    return;
  }

  state.classColors = state.catalog.class_colors;
  state.materialColors = state.catalog.material_colors;
  const paths = state.splits.map((s) => s.path);
  $("#data-path").textContent = paths.length > 1 ? paths[0].replace(/[\\/][^\\/]+$/, "") : paths[0];
  state.split = state.splits[0].name;
  renderSplitSwitch();
  renderLabelChips();
  renderModelFilters();
  renderModelList();

  if (location.hash.startsWith("#/samples/")) {
    await route();
    return;
  }

  await loadSamples(true);
  if (location.hash.length > 2) await route();
}

start();
