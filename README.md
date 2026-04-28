# SAM3 Demo (API + Frontend)

This repository contains a small end-to-end demo for **text-prompt segmentation** using Ultralytics SAM3, plus a lightweight browser UI for **auto-mask then edit** labeling.

- **API**: FastAPI service that runs SAM3 inference and converts masks to polygons.
- **Frontend**: Nuxt 3 + Konva canvas that uploads an image, calls the API, then lets you edit polygons.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Nuxt](https://img.shields.io/badge/Nuxt-002E3B?style=flat-square&logo=nuxtdotjs&logoColor=00DC82)
![Vue.js](https://img.shields.io/badge/Vue.js-35495E?style=flat-square&logo=vuedotjs&logoColor=4FC08D)
![TypeScript](https://img.shields.io/badge/TypeScript-007ACC?style=flat-square&logo=typescript&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![NVIDIA](https://img.shields.io/badge/NVIDIA-GPU-76B900?style=flat-square&logo=nvidia&logoColor=white)

## Screenshot

![SAM3 Demo UI](demo.png)

## Repository layout

- `sam3-demo/api/`: FastAPI app (`app/main.py`), Dockerfile, Python dependencies, and checkpoints folder.
- `sam3-demo/frontend/`: Nuxt 3 app (`app.vue`) that calls `/api/detect` and provides a polygon editor.

## Prerequisites

### SAM3 weights (`sam3.pt`)

Ultralytics requires a manual download for SAM3 weights.

- Download `sam3.pt` and place it at `sam3-demo/api/checkpoints/sam3.pt`, or
- Set `SAM3_MODEL_PATH` to an absolute path.

## Quickstart (local)

### 1) Run the API

```bash
cd sam3-demo/api
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Check readiness:

```bash
curl -sS http://localhost:8000/api/ready | python -m json.tool
```

### 2) Run the frontend

```bash
cd sam3-demo/frontend
npm install
npm run dev
```

Configure the API base URL:

- Set `NUXT_PUBLIC_API_BASE_URL=http://localhost:8000` (for example, in `.env`).
- You can also override it at runtime in the UI. The value is stored in local storage under `sam3-demo:apiBaseUrl`.

## API

### CORS

The API enables permissive CORS for demo purposes (`allow_origins=["*"]`).

### `GET /api/ready`

Returns service status and initialization errors (if any).

Example response:

```json
{
  "ready": true,
  "device": "cuda",
  "error": null,
  "yolo_ready": false,
  "yolo_error": null
}
```

### `POST /api/detect`

Runs segmentation and returns polygons (contours) extracted from predicted masks.

#### Form fields

- `file` (required): Image file.
- `text` (optional, default: `"person"`): Comma-separated prompts, for example: `"person,bus,glasses"`.
- `conf` (optional, default: `0.25`): Confidence threshold.
- `min_area` (optional, default: `32`): Minimum contour area (in pixels) to keep.
- `detector` (optional, default: `"sam3_text"`):
  - `sam3_text`: SAM3 text prompt segmentation.
  - `yolo_sam3`: YOLO box detection + SAM3 box-prompt segmentation (requires YOLO weights).
- `yolo_conf` (optional, default: `0.25`): YOLO confidence threshold (only for `yolo_sam3`).
- `yolo_pad` (optional, default: `0.08`): Padding ratio applied to YOLO boxes before SAM3 (only for `yolo_sam3`).

#### Example (SAM3 text mode)

```bash
curl -sS -X POST http://localhost:8000/api/detect \
  -F "file=@/path/to/image.jpg" \
  -F "text=person,bus,glasses" \
  -F "conf=0.25" \
  -F "min_area=64" | python -m json.tool
```

#### Response shape

- `instances`: Array of predicted instances. Each instance contains one or more polygons:
  - `polygons`: Array of polygons, where each polygon is a list of `[x, y]` points in **original image pixel coordinates**.
  - `box_xyxy` (optional): Bounding box `[x1,y1,x2,y2]` when available.
- `meta`: Request/response metadata (timing, thresholds, image size).

Example response (simplified):

```json
{
  "instances": [
    {
      "polygons": [
        [
          [12, 34],
          [18, 40],
          [22, 41]
        ]
      ],
      "box_xyxy": [10.0, 20.0, 100.0, 200.0]
    }
  ],
  "meta": {
    "conf": 0.25,
    "texts": ["person", "bus"],
    "mask_count": 3,
    "kept_count": 2,
    "min_area": 64,
    "detector": "sam3_text",
    "latency_ms": 1234,
    "image": { "width": 1920, "height": 1080 }
  }
}
```

## Frontend behavior (Nuxt + Konva)

- **Upload**: Pick one or more images; the UI keeps a thumbnail strip for fast switching.
- **Detect**: Clicking **Detect** uploads the active image as `multipart/form-data` to `POST /api/detect`.
- **Polygon coordinate mapping**:
  - The API returns polygons in original image coordinates.
  - The frontend scales them into the Konva “stage” coordinate system for display/editing.
- **Editing**:
  - Toggle **Draw polygon** to show/hide polygons (and switch between editing vs panning).
  - Hold **Shift** and click to add points; double-click to finish a new polygon.
  - Drag vertices to adjust; press **Delete/Backspace** to remove the selected polygon.

## Configuration

### API environment variables

- `SAM3_MODEL_PATH` (default: `checkpoints/sam3.pt`): Path to `sam3.pt`.
- `SAM3_HALF` (default: `true`): Enable half precision when supported.
- `SAM3_CONF` (default: `0.25`): Default SAM3 confidence.
- `YOLO_MODEL_PATH` (optional): If set, enables YOLO detection for `detector=yolo_sam3`.

### Frontend environment variables

- `NUXT_PUBLIC_API_BASE_URL`: Base URL for the API (for example, `http://localhost:8000`).

## Docker (API, GPU)

Build:

```bash
cd sam3-demo/api
docker build -t sam3-demo-api:latest .
```

Run (NVIDIA runtime):

```bash
docker run --rm -p 8000:8000 --gpus all \
  -e SAM3_MODEL_PATH=/app/checkpoints/sam3.pt \
  sam3-demo-api:latest
```

## ECS (GPU) notes

- Use **EC2 launch type** with NVIDIA GPU instances (for example, `g4dn.*`) and ECS GPU support.
- Set container environment variables:
  - `SAM3_MODEL_PATH=/app/checkpoints/sam3.pt`
  - `SAM3_HALF=1` (optional; depends on GPU + torch build)

## Troubleshooting

### `/api/ready` returns `ready=false`

- Confirm `sam3.pt` exists at `SAM3_MODEL_PATH` (or `sam3-demo/api/checkpoints/sam3.pt` by default).
- Check the returned `error` field for the initialization failure reason.

### `detector=yolo_sam3` fails

- Set `YOLO_MODEL_PATH` to a valid local path inside the container/host.
- Check `yolo_ready` and `yolo_error` from `/api/ready`.
