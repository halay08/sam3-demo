<template>
  <div class="page">
    <header class="header">
      <div>
        <div class="title">SAM3 Demo</div>
        <div class="subtitle">Auto-mask by text prompt, then edit polygons.</div>
      </div>
      <div class="api">
        <div class="apiRow">
          API:
          <input class="apiInput" v-model="apiBaseUrlOverride" placeholder="http://..." />
        </div>
        <div class="apiHint">
          effective: <code>{{ apiBaseUrl }}</code>
        </div>
      </div>
    </header>

    <main class="main">
      <section class="panel">
        <div class="field">
          <label>Image</label>
          <input type="file" accept="image/*" multiple @change="onPickFiles" />
          <div v-if="activeImage" class="activeFilename">
            Selected: <b>{{ activeImage.name }}</b>
          </div>
        </div>

        <div class="field">
          <label>Text prompts (comma-separated)</label>
          <input v-model="textPrompts" placeholder="person,bus,glasses" />
        </div>

        <div class="field">
          <label>Confidence ({{ conf.toFixed(2) }})</label>
          <input class="range" type="range" min="0" max="1" step="0.05" v-model.number="conf" />
        </div>

        <div class="field">
          <label>Min area ({{ minArea }})</label>
          <input class="range" type="range" min="0" max="2000" step="32" v-model.number="minArea" />
        </div>

        <div class="field row">
          <button class="btnPrimary" :disabled="!activeImage || loading" @click="runDetect">
            <span v-if="loading" class="spinner" aria-hidden="true"></span>
            <span>{{ loading ? "Detecting…" : "Detect" }}</span>
          </button>
          <label class="row">
            <input type="checkbox" v-model="drawMode" />
            Draw polygon
          </label>
        </div>

        <div class="field">
          <label>Status</label>
          <div class="status">
            <div v-if="loading">Running inference…</div>
            <div v-else-if="error" class="error">{{ error }}</div>
            <div v-else-if="activeImage?.meta">
              latency: <b>{{ activeImage.meta.latency_ms }}</b> ms, instances:
              <b>{{ polygons.length }}</b>
            </div>
            <div v-else>Pick an image and click Detect.</div>
          </div>
          <div class="debugStatus">
            <div>imageUrl: <b>{{ activeImage?.url ? "set" : "empty" }}</b></div>
            <div>imageLoaded: <b>{{ konvaImage ? "yes" : "no" }}</b></div>
            <div>stage: <b>{{ stageW }}×{{ stageH }}</b></div>
          </div>
        </div>

        <div class="hint">
          - Toggle "Draw polygon" to show/hide masks.<br />
          - Hold Shift and click to add points, double-click to finish polygon.<br />
          - Drag points to adjust (simple editor).
        </div>
      </section>

      <section class="canvas">
        <div v-if="!activeImage" class="empty">No image</div>
        <div v-else class="canvasInner">
          <div v-if="images.length" class="thumbRow">
            <button
              v-for="(it, idx) in images"
              :key="it.id"
              class="thumbChip"
              :class="{ active: idx === activeIdx }"
              type="button"
              @pointerdown.prevent="selectImage(idx)"
              :title="idx === activeIdx ? `Selected: ${it.name}` : it.name"
            >
              <div v-if="it.thumbSrc" class="thumbThumbWrap">
                <img
                  class="thumbChipImg"
                  :src="it.thumbSrc"
                  :alt="it.name"
                  loading="lazy"
                  decoding="async"
                  @load="(e) => onThumbImgLoad(it, e)"
                  @error="() => (it.thumbLoaded = false)"
                />
                <div v-if="!it.thumbLoaded" class="thumbThumbOverlay" aria-hidden="true">
                  <span class="thumbSpinner" aria-hidden="true"></span>
                </div>
              </div>
              <div
                v-else
                class="thumbChipPlaceholder thumbLazySentinel"
                :data-thumb-id="it.id"
                aria-hidden="true"
              >
                <span class="thumbSpinner" aria-hidden="true"></span>
              </div>
              <div v-if="it.meta" class="thumbBadge" :title="`instances: ${it.polygons.length}`">
                {{ it.polygons.length }}
              </div>
            </button>
          </div>

          <div class="stageWrap">
          <div v-if="activeImage.loading && !activeImage.loaded" class="imgLoadingOverlay">
            Loading image…
          </div>
          <ClientOnly>
            <v-stage
              ref="stageRef"
              :key="stageKey"
              :config="{
                width: stageW,
                height: stageH,
                x: viewX,
                y: viewY,
                scaleX: viewScale,
                scaleY: viewScale,
                draggable: stageDraggable
              }"
              @mousedown="onStageMouseDown"
              @mousemove="onStageMouseMove"
              @mouseup="onStageMouseUp"
              @mouseleave="onStageMouseUp"
              @dblclick="onStageDoubleClick"
              @wheel="onStageWheel"
            >
              <v-layer>
                <v-image
                  :key="activeImage.url"
                  :config="{
                    image: konvaImageEl,
                    x: 0,
                    y: 0,
                    width: stageW,
                    height: stageH
                  }"
                />

                <template v-if="drawMode">
                  <template v-for="(poly, idx) in polygons" :key="idx">
                    <v-line
                      :config="{
                        name: `poly-${idx}`,
                        points: poly.flatMap((p) => [p.x, p.y]),
                        closed: true,
                        stroke:
                          selectedPolyIdx === idx
                            ? '#34d399'
                            : hoveredPolyIdx === idx
                              ? 'rgba(34,197,94,0.95)'
                              : 'rgba(34,197,94,0.78)',
                        strokeWidth:
                          (selectedPolyIdx === idx ? 4.6 : hoveredPolyIdx === idx ? 3.8 : 3.2) * invScale,
                        hitStrokeWidth: 28 * invScale,
                        lineJoin: 'round',
                        lineCap: 'round',
                        fill: 'rgba(34,197,94,0.12)'
                      }"
                      @mousedown="() => selectPolygon(idx)"
                      @mouseenter="() => (hoveredPolyIdx = idx)"
                      @mouseleave="() => (hoveredPolyIdx = -1)"
                    />
                    <template v-if="selectedPolyIdx === idx">
                      <template v-for="(mp, mIdx) in midpoints(poly)" :key="`m-${idx}-${mIdx}`">
                        <v-circle
                          :config="{
                            x: mp.x,
                            y: mp.y,
                            radius: 4.6 * invScale,
                            fill: 'rgba(255, 255, 255, 0.98)',
                            stroke: 'rgba(59, 130, 246, 0.95)',
                            strokeWidth: 1.25 * invScale,
                            opacity: 0.5,
                            hitStrokeWidth: 36 * invScale
                          }"
                        />
                      </template>

                      <template v-for="(pt, pIdx) in poly" :key="`${idx}-${pIdx}`">
                        <v-circle
                          :config="{
                            x: pt.x,
                            y: pt.y,
                            radius: 5.8 * invScale,
                            fill: 'rgba(255, 255, 255, 0.98)',
                            stroke: 'rgba(59, 130, 246, 0.95)',
                            strokeWidth: 1.25 * invScale,
                            hitStrokeWidth: 38 * invScale
                          }"
                        />
                      </template>
                    </template>
                  </template>

                  <v-line
                    v-if="draft.length >= 2"
                    :config="{
                      points: draft.flatMap((p) => [p.x, p.y]),
                      closed: false,
                      stroke: '#60a5fa',
                      strokeWidth: 3.4 * invScale,
                      hitStrokeWidth: 28 * invScale,
                      lineJoin: 'round',
                      lineCap: 'round'
                    }"
                  />
                  <template v-for="(pt, i) in draft" :key="`d-${i}`">
                    <v-circle
                      :config="{
                        x: pt.x,
                        y: pt.y,
                        radius: 5.2 * invScale,
                        fill: 'rgba(255, 255, 255, 0.98)',
                        stroke: '#60a5fa',
                        strokeWidth: 1.2 * invScale,
                        hitStrokeWidth: 28 * invScale
                      }"
                    />
                  </template>
                </template>
              </v-layer>
            </v-stage>
            <template #fallback>
              <div class="empty">Loading canvas…</div>
            </template>
          </ClientOnly>
          </div>
        </div>
      </section>
    </main>
  </div>
</template>

<script setup lang="ts">
type Pt = { x: number; y: number };
type DetectMeta = { latency_ms: number; image: { width: number; height: number } };

type ImageItem = {
  id: string;
  name: string;
  file: File;
  url: string;
  thumbSrc: string | null; // lazy: chỉ set khi thumbnail vào viewport
  thumbLoaded: boolean; // true khi thumbnail <img> load xong
  konvaImage: HTMLImageElement | null;
  konvaCanvas: HTMLCanvasElement | null;
  loaded: boolean;
  loading: boolean;
  origW: number | null; // kích thước ảnh gốc (từ API meta.image)
  origH: number | null;
  stageW: number;
  stageH: number;
  polygons: Pt[][];
  meta: DetectMeta | null;
  lastResponse: string;
};

const config = useRuntimeConfig();
const apiBaseUrlOverride = ref<string>("");
const apiBaseUrl = computed(() => {
  const raw = (apiBaseUrlOverride.value || String(config.public.apiBaseUrl || "")).trim();
  return raw.replace(/\/+$/, "");
});

onMounted(() => {
  apiBaseUrlOverride.value = localStorage.getItem("sam3-demo:apiBaseUrl") || "";
});
watch(apiBaseUrlOverride, (v) => {
  localStorage.setItem("sam3-demo:apiBaseUrl", v || "");
});

const images = ref<ImageItem[]>([]);
const activeIdx = ref<number>(-1);
const activeImage = computed(() => (activeIdx.value >= 0 ? images.value[activeIdx.value] : null));

const konvaImage = shallowRef<HTMLImageElement | HTMLCanvasElement | null>(null);
const konvaImageEl = computed(() => konvaImage.value || undefined);
const stageW = computed(() => activeImage.value?.stageW ?? 900);
const stageH = computed(() => activeImage.value?.stageH ?? 600);
const stageKey = computed(() => {
  const it = activeImage.value;
  if (!it) return `empty:${Date.now()}`;
  return `${it.id}:${it.stageW}x${it.stageH}`;
});

const conf = ref<number>(0.15);
const minArea = ref<number>(16);

const textPrompts = ref<string>("water leak");
const loading = ref(false);
const error = ref<string>("");

const polygons = computed({
  get() {
    return activeImage.value?.polygons ?? [];
  },
  set(v: Pt[][]) {
    if (!activeImage.value) return;
    activeImage.value.polygons = v;
  },
});

// Checkbox "Draw polygon": bật/tắt hiển thị mask polygon trên ảnh
const drawMode = ref(true);
const draft = ref<Pt[]>([]);
const selectedPolyIdx = ref<number>(-1);
let hoveredPolyIdx = ref<number>(-1);

// Edit state (redo: stage-driven like polygon editors)
type DragMode = "none" | "vertex" | "polygon";
const dragMode = ref<DragMode>("none");
const dragPolyIdx = ref<number>(-1);
const dragVertexIdx = ref<number>(-1);
const dragStartPos = ref<Pt | null>(null);
const dragStartPoly = ref<Pt[] | null>(null);

let thumbObserver: IntersectionObserver | null = null;

function selectPolygon(idx: number) {
  selectedPolyIdx.value = idx;
}

async function onThumbImgLoad(it: ImageItem, e: Event) {
  // `load` fires when the resource is fetched, but decode/paint may still be pending.
  // Keep spinner until decode completes for a "no-gap" UX.
  it.thumbLoaded = false;
  const img = e.target as HTMLImageElement | null;
  if (!img) {
    it.thumbLoaded = true;
    return;
  }
  try {
    if (typeof img.decode === "function") {
      await img.decode();
    }
    // Ensure browser has a chance to paint the decoded image before hiding spinner.
    await new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => r())));
  } catch {
    // decode may reject for cross-origin or aborted loads; still allow showing the image.
  } finally {
    it.thumbLoaded = true;
  }
}

// Zoom / Pan cho Konva stage (giống trải nghiệm sandbox)
const stageRef = ref<any>(null);
const viewScale = ref<number>(1);
const viewX = ref<number>(0);
const viewY = ref<number>(0);
const VIEW_MIN_SCALE = 0.3;
const VIEW_MAX_SCALE = 20;
const stageDraggable = ref<boolean>(true);
const invScale = computed(() => 1 / Math.max(0.0001, viewScale.value));

function resetView() {
  viewScale.value = 1;
  viewX.value = 0;
  viewY.value = 0;
}

function toWorld(pos: Pt): Pt {
  return { x: (pos.x - viewX.value) / viewScale.value, y: (pos.y - viewY.value) / viewScale.value };
}

function hitVertex(poly: Pt[], p: Pt, r = 10): number {
  let best = -1;
  let bestD = r * r;
  for (let i = 0; i < poly.length; i++) {
    const dx = poly[i].x - p.x;
    const dy = poly[i].y - p.y;
    const d = dx * dx + dy * dy;
    if (d <= bestD) {
      bestD = d;
      best = i;
    }
  }
  return best;
}

function hitMidpointEdge(poly: Pt[], p: Pt, r = 10): number {
  let best = -1;
  let bestD = r * r;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % poly.length];
    const mx = (a.x + b.x) / 2;
    const my = (a.y + b.y) / 2;
    const dx = mx - p.x;
    const dy = my - p.y;
    const d = dx * dx + dy * dy;
    if (d <= bestD) {
      bestD = d;
      best = i; // edge i->i+1
    }
  }
  return best;
}

function pointInPoly(poly: Pt[], p: Pt): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x, yi = poly[i].y;
    const xj = poly[j].x, yj = poly[j].y;
    const intersect = yi > p.y !== yj > p.y && p.x < ((xj - xi) * (p.y - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function clearPolygons() {
  if (!activeImage.value) return;
  activeImage.value.polygons = [];
  draft.value = [];
  selectedPolyIdx.value = -1;
  hoveredPolyIdx.value = -1;
}

function _makeId() {
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

async function _loadIntoItem(it: ImageItem) {
  if (it.loading || it.loaded) return;
  it.loading = true;
  try {
    const maxW = 1200;

    // Ưu tiên decode + resize bằng createImageBitmap để chuyển ảnh mượt khi chọn thumbnail.
    if ("createImageBitmap" in window) {
      const bmp = await createImageBitmap(it.file, {
        resizeWidth: maxW,
        resizeQuality: "high",
      } as any);

      const canvas = document.createElement("canvas");
      canvas.width = bmp.width;
      canvas.height = bmp.height;
      const ctx = canvas.getContext("2d");
      if (ctx) ctx.drawImage(bmp as any, 0, 0);
      try {
        (bmp as any).close?.();
      } catch {
        // best-effort
      }

      it.konvaCanvas = canvas;
      it.stageW = canvas.width;
      it.stageH = canvas.height;
      it.loaded = true;
      it.loading = false;

      if (activeImage.value?.id === it.id) {
        konvaImage.value = canvas;
        resetView();
      }
      return;
    }

    // Fallback: HTMLImageElement
    const img = new Image();
    (img as any).decoding = "async";
    img.crossOrigin = "anonymous";
    img.onload = () => {
      it.konvaImage = img;
      it.loaded = true;
      it.loading = false;
      const scale = Math.min(1, maxW / img.width);
      it.stageW = Math.round(img.width * scale);
      it.stageH = Math.round(img.height * scale);
      if (activeImage.value?.id === it.id) {
        konvaImage.value = img;
        resetView();
      }
    };
    img.onerror = () => {
      it.loaded = false;
      it.loading = false;
    };
    img.src = it.url;
  } catch {
    it.loaded = false;
    it.loading = false;
  }
}

function selectImage(idx: number) {
  if (idx < 0 || idx >= images.value.length) return;
  if (idx === activeIdx.value) return;

  // Make selection highlight update immediately (use pointerdown for snappy feel).
  activeIdx.value = idx;

  // Ensure active thumbnail starts loading immediately (without rebuilding observers).
  const active = images.value[idx];
  if (active && !active.thumbSrc) {
    active.thumbSrc = active.url;
    active.thumbLoaded = false;
  }

  // IMPORTANT:
  // rAF callbacks run BEFORE paint. If we do work inside the first rAF, it can delay
  // the active border from showing. Use double-rAF: 1st lets browser paint, 2nd does work.
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      const it = images.value[idx];
      if (!it) return;

      // Ensure image is loading; if not yet loaded, keep konvaImage null until onload.
      if (!it.loaded && !it.loading) {
        _loadIntoItem(it);
      }
      konvaImage.value = it.konvaCanvas || it.konvaImage;

      // Reset edit UI when switching images
      draft.value = [];
      selectedPolyIdx.value = it.polygons.length ? 0 : -1;
      hoveredPolyIdx.value = -1;
      dragMode.value = "none";
      dragPolyIdx.value = -1;
      dragVertexIdx.value = -1;
      dragStartPos.value = null;
      dragStartPoly.value = null;
      stageDraggable.value = true;
      resetView();
    });
  });
}

function onPickFiles(e: Event) {
  error.value = "";
  const input = e.target as HTMLInputElement;
  const files = Array.from(input.files ?? []);
  if (!files.length) return;
  // Allow picking same files again
  input.value = "";

  // Append files to list (keep existing)
  const next = files.map((f) => {
    const url = URL.createObjectURL(f);
    const it: ImageItem = {
      id: _makeId(),
      name: f.name,
      file: f,
      url,
      thumbSrc: null,
      thumbLoaded: false,
      konvaImage: null,
      konvaCanvas: null,
      loaded: false,
      loading: false,
      origW: null,
      origH: null,
      stageW: 900,
      stageH: 600,
      polygons: [],
      meta: null,
      lastResponse: "",
    };
    return it;
  });
  images.value = [...images.value, ...next];

  // Auto-select first newly added if none selected
  if (activeIdx.value < 0) {
    selectImage(0);
  }
}

function _setupThumbLazyObserver() {
  thumbObserver?.disconnect();
  thumbObserver = null;

  if (!images.value.length) return;

  // Snapshot map at setup time; ok because we re-setup on list changes.
  const byId = new Map(images.value.map((it) => [it.id, it]));
  const rootEl = document.querySelector(".thumbRow");

  thumbObserver = new IntersectionObserver(
    (entries) => {
      for (const ent of entries) {
        if (!ent.isIntersecting) continue;
        const el = ent.target as HTMLElement;
        const id = el.getAttribute("data-thumb-id") || "";
        const it = byId.get(id);
        if (it && !it.thumbSrc) {
          it.thumbSrc = it.url;
          it.thumbLoaded = false;
        }
        thumbObserver?.unobserve(ent.target);
      }
    },
    // Prefetch window nhỏ để tránh load hàng loạt thumbnails
    { root: rootEl, rootMargin: "24px", threshold: 0.2 }
  );

  requestAnimationFrame(() => {
    const nodes = Array.from(
      document.querySelectorAll<HTMLElement>(".thumbLazySentinel[data-thumb-id]")
    );
    for (const node of nodes) {
      const id = node.getAttribute("data-thumb-id") || "";
      const it = byId.get(id);
      if (!it) continue;
      // Active thumb: load ngay lập tức
      if (images.value[activeIdx.value]?.id === id && !it.thumbSrc) {
        it.thumbSrc = it.url;
        it.thumbLoaded = false;
      }
      if (!it.thumbSrc) thumbObserver?.observe(node);
    }
  });
}

watch(
  () => images.value.map((i) => i.id).join(","),
  () => _setupThumbLazyObserver(),
  { flush: "post" }
);

onMounted(() => _setupThumbLazyObserver());
onBeforeUnmount(() => {
  thumbObserver?.disconnect();
  thumbObserver = null;
});

function onStageWheel(e: any) {
  // Chỉ zoom khi đã có ảnh
  if (!konvaImage.value) return;

  e?.evt?.preventDefault?.();
  const deltaY = Number(e?.evt?.deltaY || 0);
  const direction = deltaY > 0 ? 1 : -1;
  const factor = direction > 0 ? 0.92 : 1.08;

  const stage = stageRef.value?.getNode?.();
  const pointer = stage?.getPointerPosition?.();
  if (!pointer) return;

  const oldScale = viewScale.value;
  const nextScale = Math.min(VIEW_MAX_SCALE, Math.max(VIEW_MIN_SCALE, oldScale * factor));
  if (nextScale === oldScale) return;

  // Zoom-to-pointer: giữ vị trí con trỏ cố định khi zoom
  const mousePointTo = {
    x: (pointer.x - viewX.value) / oldScale,
    y: (pointer.y - viewY.value) / oldScale,
  };
  viewX.value = pointer.x - mousePointTo.x * nextScale;
  viewY.value = pointer.y - mousePointTo.y * nextScale;
  viewScale.value = nextScale;
}

function _scaleToStage(x: number, y: number) {
  const it = activeImage.value;
  const ow = it?.origW || null;
  const oh = it?.origH || null;
  if (ow && oh) {
    return { x: (x * stageW.value) / ow, y: (y * stageH.value) / oh };
  }
  // fallback (best-effort)
  const baseW = (konvaImage.value as any)?.width || stageW.value;
  const baseH = (konvaImage.value as any)?.height || stageH.value;
  const sx = stageW.value / Math.max(1, baseW);
  const sy = stageH.value / Math.max(1, baseH);
  return { x: x * sx, y: y * sy };
}

function _scaleFromStage(x: number, y: number) {
  const it = activeImage.value;
  const ow = it?.origW || null;
  const oh = it?.origH || null;
  if (ow && oh) {
    return { x: (x * ow) / stageW.value, y: (y * oh) / stageH.value };
  }
  // fallback (best-effort)
  const baseW = (konvaImage.value as any)?.width || stageW.value;
  const baseH = (konvaImage.value as any)?.height || stageH.value;
  const sx = baseW / Math.max(1, stageW.value);
  const sy = baseH / Math.max(1, stageH.value);
  return { x: x * sx, y: y * sy };
}

async function runDetect() {
  if (!activeImage.value) return;
  loading.value = true;
  error.value = "";
  activeImage.value.meta = null;
  activeImage.value.polygons = [];
  draft.value = [];
  activeImage.value.lastResponse = "";

  try {
    const fd = new FormData();
    fd.append("file", activeImage.value.file);
    fd.append("text", textPrompts.value);
    fd.append("conf", String(conf.value));
    fd.append("min_area", String(minArea.value));

    const res = await fetch(`${apiBaseUrl.value}/api/detect`, {
      method: "POST",
      body: fd,
    });
    const data = await res.json();
    activeImage.value.lastResponse = JSON.stringify(data, null, 2);
    if (!res.ok) {
      throw new Error(data?.detail || `HTTP ${res.status}`);
    }

    activeImage.value.meta = data.meta as DetectMeta;
    // Lưu kích thước ảnh gốc để scale polygons đúng theo preview/stage
    activeImage.value.origW = Number(data?.meta?.image?.width || 0) || null;
    activeImage.value.origH = Number(data?.meta?.image?.height || 0) || null;
    const instances = Array.isArray(data.instances) ? data.instances : [];
    const next: Pt[][] = [];
    for (const inst of instances) {
      const polys = Array.isArray(inst.polygons) ? inst.polygons : [];
      for (const poly of polys) {
        const pts = (Array.isArray(poly) ? poly : [])
          .filter((p) => Array.isArray(p) && p.length === 2)
          .map((p) => ({ x: Number(p[0]), y: Number(p[1]) }));
        if (pts.length >= 3) {
          // Convert coords from original image space -> stage space
          const stagePts = pts.map((p) => _scaleToStage(p.x, p.y));
          next.push(stagePts);
        }
      }
    }
    polygons.value = next.map((p) => beautifyPolygon(p, 80));
    selectedPolyIdx.value = polygons.value.length ? 0 : -1;
  } catch (e: any) {
    error.value = String(e?.message || e);
  } finally {
    loading.value = false;
  }
}

function onStageMouseDown(e: any) {
  const stage = e?.target?.getStage?.();
  if (!stage) return;
  const pos = stage.getPointerPosition?.();
  if (!pos) return;
  const p = toWorld({ x: pos.x, y: pos.y });

  // Checkbox OFF -> không hiển thị mask, và click/drag chỉ pan.
  if (!drawMode.value) {
    selectedPolyIdx.value = -1;
    stageDraggable.value = true;
    try {
      stage.draggable(true);
    } catch {
      // best-effort
    }
    return;
  }

  // Giữ tính năng "vẽ polygon mới" nhưng không phụ thuộc checkbox:
  // Shift + click để thêm điểm, double-click để kết thúc.
  if (e?.evt?.shiftKey) {
    stageDraggable.value = false;
    draft.value = [...draft.value, p];
    return;
  }

  // Nếu click trực tiếp lên polygon line (stroke), ưu tiên chọn polygon theo hit của Konva.
  // Tránh việc hit-test hình học bị miss khi click đúng trên stroke nhưng ngoài fill.
  try {
    const target = e?.target;
    const cls = target?.getClassName?.();
    if (cls === "Line") {
      const nm = target?.name?.() || target?.attrs?.name || "";
      const m = String(nm).match(/^poly-(\d+)$/);
      if (m) {
        const idx = Number(m[1]);
        const poly = polygons.value[idx];
        if (poly) {
          selectedPolyIdx.value = idx;
          stageDraggable.value = false;
          dragMode.value = "polygon";
          dragPolyIdx.value = idx;
          dragStartPos.value = p;
          dragStartPoly.value = poly.map((q) => ({ ...q }));
          return;
        }
      }
    }
  } catch {
    // best-effort
  }

  // Editing: click should auto-select the polygon (Roboflow-style)
  const hit = findHit(p);
  if (!hit) {
    selectedPolyIdx.value = -1;
    // Click vào nền thì cho phép pan (drag stage)
    stageDraggable.value = true;
    try {
      stage.draggable(true);
    } catch {
      // best-effort
    }
    return;
  }

  selectedPolyIdx.value = hit.polyIdx;
  const poly = polygons.value[hit.polyIdx];
  if (!poly) return;

  if (hit.kind === "vertex") {
    // Drag trúng point thì KHÔNG được kéo stage/image
    stageDraggable.value = false;
    try {
      stage.stopDrag?.();
      stage.draggable(false);
    } catch {
      // best-effort
    }
    dragMode.value = "vertex";
    dragPolyIdx.value = hit.polyIdx;
    dragVertexIdx.value = hit.vertexIdx;
    dragStartPos.value = p;
    dragStartPoly.value = poly.map((q) => ({ ...q }));
    return;
  }

  if (hit.kind === "midpoint") {
    stageDraggable.value = false;
    try {
      stage.stopDrag?.();
      stage.draggable(false);
    } catch {
      // best-effort
    }
    const insertAt = hit.edgeIdx + 1;
    const next = poly.slice();
    next.splice(insertAt, 0, { ...p });
    polygons.value = polygons.value.map((pp, i) => (i === hit.polyIdx ? next : pp));
    dragMode.value = "vertex";
    dragPolyIdx.value = hit.polyIdx;
    dragVertexIdx.value = insertAt;
    dragStartPos.value = p;
    dragStartPoly.value = next.map((q) => ({ ...q }));
    return;
  }

  if (hit.kind === "inside") {
    stageDraggable.value = false;
    try {
      stage.stopDrag?.();
      stage.draggable(false);
    } catch {
      // best-effort
    }
    dragMode.value = "polygon";
    dragPolyIdx.value = hit.polyIdx;
    dragStartPos.value = p;
    dragStartPoly.value = poly.map((q) => ({ ...q }));
    return;
  }
}

type Hit =
  | { kind: "vertex"; polyIdx: number; vertexIdx: number; dist2: number }
  | { kind: "midpoint"; polyIdx: number; edgeIdx: number; dist2: number }
  | { kind: "inside"; polyIdx: number };

function findHit(p: Pt): Hit | null {
  // Priority: vertex > midpoint > inside polygon
  let bestVertex: Hit | null = null;
  let bestMid: Hit | null = null;
  let insideIdx = -1;

  // Hit radius in WORLD units so it stays ~constant in SCREEN pixels.
  // When zooming out (viewScale < 1), invScale > 1 so we expand the hit radius.
  const r = 12 * invScale.value;

  for (let polyIdx = 0; polyIdx < polygons.value.length; polyIdx++) {
    const poly = polygons.value[polyIdx];
    if (!poly || poly.length < 3) continue;

    const v = hitVertex(poly, p, r);
    if (v >= 0) {
      const dx = poly[v].x - p.x;
      const dy = poly[v].y - p.y;
      const dist2 = dx * dx + dy * dy;
      if (!bestVertex || dist2 < (bestVertex as any).dist2) {
        bestVertex = { kind: "vertex", polyIdx, vertexIdx: v, dist2 };
      }
    }

    const e = hitMidpointEdge(poly, p, r);
    if (e >= 0) {
      const a = poly[e];
      const b = poly[(e + 1) % poly.length];
      const mx = (a.x + b.x) / 2;
      const my = (a.y + b.y) / 2;
      const dx = mx - p.x;
      const dy = my - p.y;
      const dist2 = dx * dx + dy * dy;
      if (!bestMid || dist2 < (bestMid as any).dist2) {
        bestMid = { kind: "midpoint", polyIdx, edgeIdx: e, dist2 };
      }
    }

    if (insideIdx < 0 && pointInPoly(poly, p)) insideIdx = polyIdx;
  }

  if (bestVertex) return bestVertex;
  if (bestMid) return bestMid;
  if (insideIdx >= 0) return { kind: "inside", polyIdx: insideIdx };
  return null;
}

function onStageMouseMove(e: any) {
  if (!drawMode.value) return;
  if (dragMode.value === "none") return;
  const stage = e?.target?.getStage?.();
  const pos = stage?.getPointerPosition?.();
  if (!pos || !dragStartPos.value || !dragStartPoly.value) return;
  const p = toWorld({ x: pos.x, y: pos.y });
  const dx = p.x - dragStartPos.value.x;
  const dy = p.y - dragStartPos.value.y;

  const idx = dragPolyIdx.value;
  if (idx < 0) return;
  const base = dragStartPoly.value;

  if (dragMode.value === "polygon") {
    const moved = base.map((q) => ({ x: q.x + dx, y: q.y + dy }));
    polygons.value = polygons.value.map((pp, i) => (i === idx ? moved : pp));
    return;
  }

  if (dragMode.value === "vertex") {
    const v = dragVertexIdx.value;
    if (v < 0 || v >= base.length) return;
    const next = base.map((q) => ({ ...q }));
    next[v] = { x: base[v].x + dx, y: base[v].y + dy };
    polygons.value = polygons.value.map((pp, i) => (i === idx ? next : pp));
  }
}

function onStageMouseUp() {
  if (!drawMode.value) return;
  if (dragMode.value === "none") return;
  // IMPORTANT: Do NOT auto-resample/beautify on mouse up.
  // Labeling tools keep vertices stable; any automatic "tidy" feels wrong during editing.
  dragMode.value = "none";
  dragPolyIdx.value = -1;
  dragVertexIdx.value = -1;
  dragStartPos.value = null;
  dragStartPoly.value = null;
  // Thả chuột xong thì cho phép pan lại
  stageDraggable.value = true;
  try {
    stageRef.value?.getNode?.()?.draggable?.(true);
  } catch {
    // best-effort
  }
}

function onStageDoubleClick() {
  if (!drawMode.value) return;
  if (draft.value.length >= 3) {
    const simplified = beautifyPolygon(draft.value, 80);
    polygons.value = [...polygons.value, simplified];
    selectedPolyIdx.value = polygons.value.length - 1;
  }
  draft.value = [];
}

function midpoints(poly: Pt[]): Pt[] {
  if (poly.length < 2) return [];
  const out: Pt[] = [];
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % poly.length];
    out.push({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
  }
  return out;
}

onMounted(() => {
  window.addEventListener("keydown", onKeyDown);
});
onBeforeUnmount(() => {
  window.removeEventListener("keydown", onKeyDown);
});

function onKeyDown(e: KeyboardEvent) {
  if (e.key !== "Delete" && e.key !== "Backspace") return;
  if (selectedPolyIdx.value < 0) return;
  const idx = selectedPolyIdx.value;
  polygons.value = polygons.value.filter((_, i) => i !== idx);
  selectedPolyIdx.value = polygons.value.length ? Math.min(idx, polygons.value.length - 1) : -1;
}

function beautifyPolygon(points: Pt[], maxPoints: number): Pt[] {
  // Làm polygon nhìn "xịn" kiểu Roboflow:
  // - Bỏ điểm trùng
  // - RDP nhẹ để giữ góc chính
  // - Resample theo khoảng cách để ra số điểm đều (mượt khi dùng tension)
  const cleaned = dedupe(points);
  if (cleaned.length < 3) return cleaned;

  const eps = 1.6 / Math.max(0.6, viewScale.value); // zoom in -> giữ chi tiết hơn
  const simplified = rdp(cleaned, eps);
  const resampled = simplified.length > maxPoints ? resampleClosed(simplified, maxPoints) : simplified;
  return resampled;
}

function dedupe(pts: Pt[]): Pt[] {
  const out: Pt[] = [];
  for (const p of pts) {
    const last = out[out.length - 1];
    if (!last || last.x !== p.x || last.y !== p.y) out.push({ x: p.x, y: p.y });
  }
  // Nếu point cuối == point đầu thì bỏ bớt (Konva closed sẽ tự đóng)
  if (out.length >= 2) {
    const a = out[0];
    const b = out[out.length - 1];
    if (a.x === b.x && a.y === b.y) out.pop();
  }
  return out;
}

function resampleClosed(pts: Pt[], targetCount: number): Pt[] {
  // Resample polygon theo chu vi để điểm phân bố đều (nhìn mượt hơn).
  const p = pts.slice();
  if (p.length < 3) return p;
  const per = perimeter(p);
  if (per <= 0) return p;

  const step = per / targetCount;
  const out: Pt[] = [];
  let distAcc = 0;

  for (let i = 0; i < p.length; i++) {
    const a = p[i];
    const b = p[(i + 1) % p.length];
    const seg = Math.hypot(b.x - a.x, b.y - a.y);
    if (seg <= 0) continue;

    let t = 0;
    while (distAcc + seg * (1 - t) >= step) {
      const remain = step - distAcc;
      const dt = remain / seg;
      t += dt;
      const x = a.x + (b.x - a.x) * t;
      const y = a.y + (b.y - a.y) * t;
      out.push({ x, y });
      distAcc = 0;
    }
    distAcc += seg * (1 - t);
  }

  return out.length >= 3 ? out.slice(0, targetCount) : p;
}

function perimeter(pts: Pt[]): number {
  let s = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    s += Math.hypot(b.x - a.x, b.y - a.y);
  }
  return s;
}

function rdp(pts: Pt[], eps: number): Pt[] {
  if (pts.length <= 2) return pts;
  const first = pts[0];
  const last = pts[pts.length - 1];

  let maxDist = -1;
  let index = -1;
  for (let i = 1; i < pts.length - 1; i++) {
    const d = pointLineDistance(pts[i], first, last);
    if (d > maxDist) {
      maxDist = d;
      index = i;
    }
  }

  if (maxDist > eps && index >= 0) {
    const left = rdp(pts.slice(0, index + 1), eps);
    const right = rdp(pts.slice(index), eps);
    return [...left.slice(0, -1), ...right];
  }
  return [first, last];
}

function pointLineDistance(p: Pt, a: Pt, b: Pt): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  if (dx === 0 && dy === 0) {
    const ox = p.x - a.x;
    const oy = p.y - a.y;
    return Math.sqrt(ox * ox + oy * oy);
  }
  const t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / (dx * dx + dy * dy);
  const tt = Math.max(0, Math.min(1, t));
  const projX = a.x + tt * dx;
  const projY = a.y + tt * dy;
  const ex = p.x - projX;
  const ey = p.y - projY;
  return Math.sqrt(ex * ex + ey * ey);
}
</script>

<style>
.page {
  font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica,
    Arial, "Apple Color Emoji", "Segoe UI Emoji";
  color: #0b1220;
  background: #0b1220;
  min-height: 100vh;
}
.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  padding: 18px 22px;
  background: linear-gradient(180deg, rgba(255, 255, 255, 0.07), rgba(255, 255, 255, 0));
  border-bottom: 1px solid rgba(255, 255, 255, 0.12);
}
.title {
  font-size: 18px;
  font-weight: 700;
  color: #e6edf7;
}
.subtitle {
  font-size: 13px;
  color: rgba(230, 237, 247, 0.7);
}
.api {
  font-size: 12px;
  color: rgba(230, 237, 247, 0.75);
}
.apiRow {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 8px;
  margin-bottom: 6px;
}
.apiInput {
  width: min(520px, 70vw);
  padding: 8px 10px;
  border-radius: 10px;
  border: 1px solid rgba(255, 255, 255, 0.14);
  background: rgba(0, 0, 0, 0.22);
  color: rgba(230, 237, 247, 0.92);
  outline: none;
}
.apiInput:focus {
  border-color: rgba(96, 165, 250, 0.7);
  box-shadow: 0 0 0 3px rgba(96, 165, 250, 0.15);
}
.apiHint {
  opacity: 0.85;
}
.api code {
  padding: 2px 6px;
  border-radius: 6px;
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.12);
}
.main {
  display: grid;
  grid-template-columns: 360px 1fr;
  gap: 16px;
  padding: 16px;
}
.panel {
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 14px;
  padding: 14px;
}
.field {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-bottom: 12px;
}
.field.row {
  flex-direction: row;
  align-items: center;
  gap: 10px;
}
label {
  font-size: 12px;
  color: rgba(230, 237, 247, 0.75);
}
input[type="file"],
input[type="text"],
input:not([type]) {
  color: rgba(230, 237, 247, 0.92);
}
input {
  padding: 10px 10px;
  border-radius: 10px;
  border: 1px solid rgba(255, 255, 255, 0.14);
  background: rgba(0, 0, 0, 0.22);
  outline: none;
  box-sizing: border-box;
}
button {
  height: 46px;
  padding: 0 16px;
  border-radius: 10px;
  border: 1px solid rgba(255, 255, 255, 0.16);
  background: rgba(255, 255, 255, 0.12);
  color: rgba(230, 237, 247, 0.92);
  cursor: pointer;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  line-height: normal;
}
button:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
.btnPrimary {
  background: linear-gradient(180deg, rgba(96, 165, 250, 0.95), rgba(59, 130, 246, 0.9));
  border-color: rgba(96, 165, 250, 0.55);
  color: rgba(255, 255, 255, 0.96);
  box-shadow: 0 10px 24px rgba(59, 130, 246, 0.18);
  display: inline-flex;
  align-items: center;
  gap: 10px;
  white-space: nowrap;
  min-width: 140px;
  justify-content: center;
  flex: 0 0 auto;
  height: 46px;
  padding: 0 18px;
  line-height: normal;
  font-size: 14px;
  box-sizing: border-box;
  overflow: visible;
}

.field.row {
  flex-wrap: wrap;
}

label.row {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  min-height: 46px;
  line-height: normal;
}
.btnPrimary:hover:enabled {
  filter: brightness(1.02);
  border-color: rgba(147, 197, 253, 0.7);
}
.btnPrimary:active:enabled {
  transform: translateY(0.5px);
}
.spinner {
  width: 14px;
  height: 14px;
  border-radius: 999px;
  border: 2px solid rgba(255, 255, 255, 0.35);
  border-top-color: rgba(255, 255, 255, 0.95);
  animation: spin 0.8s linear infinite;
}
@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}
.status {
  font-size: 13px;
  color: rgba(230, 237, 247, 0.85);
}
.debugStatus {
  margin-top: 10px;
  font-size: 12px;
  color: rgba(230, 237, 247, 0.72);
  display: grid;
  gap: 4px;
}
.checkbox {
  margin-top: 10px;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: rgba(230, 237, 247, 0.82);
  user-select: none;
}
.checkbox input {
  accent-color: #60a5fa;
}
.range {
  width: 100%;
  max-width: 100%;
  box-sizing: border-box;
}
.htmlPreview {
  margin: 14px 22px 22px;
  padding: 12px;
  border-radius: 14px;
  border: 1px solid rgba(255, 255, 255, 0.12);
  background: rgba(255, 255, 255, 0.04);
}
.htmlPreviewTitle {
  font-size: 12px;
  color: rgba(230, 237, 247, 0.7);
  margin-bottom: 10px;
}
.htmlPreview img {
  max-width: 100%;
  border-radius: 10px;
  display: block;
}
.pre {
  margin: 0;
  max-height: 240px;
  overflow: auto;
  font-size: 12px;
  line-height: 1.45;
  color: rgba(230, 237, 247, 0.85);
  background: rgba(0, 0, 0, 0.25);
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 10px;
  padding: 10px;
}
.error {
  color: #fecaca;
}
.hint {
  font-size: 12px;
  color: rgba(230, 237, 247, 0.62);
  line-height: 1.5;
}
.canvas {
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 14px;
  padding: 12px;
  min-height: 520px;
  overflow: auto;
}
.canvasInner {
  display: grid;
  gap: 10px;
}
.empty {
  color: rgba(230, 237, 247, 0.7);
  display: grid;
  place-items: center;
  height: 520px;
}
.stageWrap {
  display: inline-block;
  background: rgba(0, 0, 0, 0.28);
  border-radius: 12px;
  padding: 10px;
  position: relative;
}
.imgLoadingOverlay {
  position: absolute;
  inset: 10px;
  border-radius: 10px;
  background: rgba(2, 6, 23, 0.55);
  border: 1px solid rgba(255, 255, 255, 0.12);
  display: grid;
  place-items: center;
  color: rgba(230, 237, 247, 0.85);
  font-size: 13px;
  z-index: 2;
  backdrop-filter: blur(4px);
}

.thumbRow {
  display: flex;
  gap: 10px;
  overflow: auto;
  padding-bottom: 4px;
}
.thumbChip {
  flex: 0 0 auto;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 0;
  border-radius: 12px;
  border: 1px solid rgba(255, 255, 255, 0.12);
  background: transparent;
  cursor: pointer;
  min-width: unset;
  position: relative;
  overflow: hidden;
}
.thumbChip:hover {
  border-color: rgba(96, 165, 250, 0.35);
}
.thumbChip.active {
  border-color: rgba(147, 197, 253, 0.95);
  background: rgba(30, 58, 138, 0.08);
  box-shadow:
    inset 0 0 0 2px rgba(59, 130, 246, 0.55),
    0 0 0 3px rgba(96, 165, 250, 0.14),
    0 14px 28px rgba(59, 130, 246, 0.14);
}
.thumbChipImg {
  width: 76px;
  height: 52px;
  object-fit: cover;
  border-radius: 12px;
  border: 0;
  background: rgba(255, 255, 255, 0.04);
  display: block;
}
.thumbThumbWrap {
  width: 76px;
  height: 52px;
  position: relative;
}
.thumbThumbOverlay {
  position: absolute;
  inset: 0;
  border-radius: 12px;
  display: grid;
  place-items: center;
  background: rgba(2, 6, 23, 0.28);
  border: 1px solid rgba(255, 255, 255, 0.10);
}
.thumbChipPlaceholder {
  width: 76px;
  height: 52px;
  border-radius: 12px;
  border: 1px solid rgba(255, 255, 255, 0.12);
  background: rgba(255, 255, 255, 0.05);
  display: grid;
  place-items: center;
}
.thumbSpinner {
  width: 14px;
  height: 14px;
  border-radius: 999px;
  border: 2px solid rgba(255, 255, 255, 0.20);
  border-top-color: rgba(255, 255, 255, 0.85);
  animation: spin 0.8s linear infinite;
}
.thumbBadge {
  position: absolute;
  right: 6px;
  top: 6px;
  padding: 2px 6px;
  border-radius: 999px;
  font-size: 11px;
  line-height: 1.2;
  color: rgba(255, 255, 255, 0.95);
  background: rgba(15, 23, 42, 0.68);
  border: 1px solid rgba(255, 255, 255, 0.14);
  backdrop-filter: blur(6px);
}

.activeFilename {
  margin-top: 8px;
  font-size: 12px;
  color: rgba(230, 237, 247, 0.72);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  max-width: 100%;
}
</style>

