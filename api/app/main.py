import io
import os
import time
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image


def _env_bool(name: str, default: bool = False) -> bool:
    val = str(os.getenv(name, "")).strip().lower()
    if not val:
        return default
    return val in ("1", "true", "yes", "y", "on")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _load_image(file_bytes: bytes) -> np.ndarray:
    # Doc anh ve RGB (numpy uint8), giu nguyen kich thuoc.
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return np.array(img)


def _pad_box_xyxy(
    box: list[float], w: int, h: int, pad_ratio: float
) -> list[float]:
    if pad_ratio <= 0:
        return box
    x1, y1, x2, y2 = box
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_ratio
    py = bh * pad_ratio
    nx1 = max(0.0, x1 - px)
    ny1 = max(0.0, y1 - py)
    nx2 = min(float(w - 1), x2 + px)
    ny2 = min(float(h - 1), y2 + py)
    return [nx1, ny1, nx2, ny2]


def _mask_to_polygons(mask: np.ndarray, min_area: int = 64) -> list[list[list[int]]]:
    """
    Convert binary mask (H,W) to polygons (list of contours), each contour is [[x,y],...].
    """
    if mask.dtype != np.uint8:
        mask_u8 = (mask > 0).astype(np.uint8) * 255
    else:
        mask_u8 = mask
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys: list[list[list[int]]] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < float(min_area):
            continue
        c = c.reshape(-1, 2)
        poly = [[int(x), int(y)] for x, y in c]
        if len(poly) >= 3:
            polys.append(poly)
    return polys


class Sam3Service:
    def __init__(self) -> None:
        self._predictor: Any | None = None
        self._device: str = "cpu"
        self._ready: bool = False
        self._error: str | None = None
        self._yolo: Any | None = None
        self._yolo_ready: bool = False
        self._yolo_error: str | None = None

    def setup(self) -> None:
        try:
            from ultralytics.models.sam import SAM3SemanticPredictor
            import torch

            model_path = os.getenv("SAM3_MODEL_PATH", "checkpoints/sam3.pt").strip()
            if not os.path.exists(model_path):
                raise RuntimeError(
                    f"Missing SAM3 weights at '{model_path}'. Place sam3.pt or set SAM3_MODEL_PATH."
                )

            use_half = _env_bool("SAM3_HALF", default=True)
            conf = float(os.getenv("SAM3_CONF", "0.25"))

            overrides = dict(
                conf=conf,
                task="segment",
                mode="predict",
                model=model_path,
                half=use_half,
                verbose=False,
            )

            self._predictor = SAM3SemanticPredictor(overrides=overrides)
            # Ensure model is initialized once at startup.
            self._predictor.setup_model()

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._ready = True
            self._error = None
            print(f"[sam3-demo] SAM3 initialized. device={self._device}, half={use_half}")
        except Exception as e:
            self._ready = False
            self._error = str(e)
            print(f"[sam3-demo] SAM3 init failed: {self._error}")

        # Optional YOLO detector (bbox). If missing, API can still run SAM3 text mode.
        try:
            from ultralytics import YOLO

            yolo_path = os.getenv("YOLO_MODEL_PATH", "").strip()
            if not yolo_path:
                self._yolo = None
                self._yolo_ready = False
                self._yolo_error = None
                print("[sam3-demo] YOLO disabled (YOLO_MODEL_PATH not set).")
            elif not os.path.exists(yolo_path):
                raise RuntimeError(
                    f"Missing YOLO weights at '{yolo_path}'. Set YOLO_MODEL_PATH to your fine-tuned model."
                )
            else:
                self._yolo = YOLO(yolo_path)
                self._yolo_ready = True
                self._yolo_error = None
                print(f"[sam3-demo] YOLO initialized. model={yolo_path}")
        except Exception as e:
            self._yolo = None
            self._yolo_ready = False
            self._yolo_error = str(e)
            print(f"[sam3-demo] YOLO init failed: {self._yolo_error}")

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def yolo_ready(self) -> bool:
        return self._yolo_ready

    @property
    def yolo_error(self) -> str | None:
        return self._yolo_error

    @property
    def device(self) -> str:
        return self._device

    @property
    def error(self) -> str | None:
        return self._error

    def detect_yolo_boxes(
        self, image_rgb: np.ndarray, conf: float
    ) -> list[list[float]]:
        """
        Run YOLO detector and return xyxy boxes in image space.
        """
        if not self._yolo or not self._yolo_ready:
            raise RuntimeError(self._yolo_error or "YOLO not ready")

        # Ultralytics YOLO accepts numpy RGB; returns Results list.
        results = self._yolo.predict(
            source=image_rgb,
            conf=float(conf),
            verbose=False,
        )
        if not results:
            return []
        r0 = results[0]
        boxes = getattr(r0, "boxes", None)
        if boxes is None or getattr(boxes, "xyxy", None) is None:
            return []

        try:
            xyxy = boxes.xyxy.detach().cpu().numpy()
        except Exception:
            xyxy = np.asarray(boxes.xyxy)

        out: list[list[float]] = []
        for i in range(int(xyxy.shape[0])):
            x1, y1, x2, y2 = [float(v) for v in xyxy[i].tolist()]
            out.append([x1, y1, x2, y2])
        return out

    def detect_text(
        self, image_rgb: np.ndarray, texts: list[str], conf: float, min_area: int
    ) -> dict[str, Any]:
        if not self._predictor or not self._ready:
            raise RuntimeError(self._error or "SAM3 not ready")

        # Apply per-request confidence threshold if supported by Ultralytics predictor.
        try:
            args = getattr(self._predictor, "args", None)
            if args is not None and hasattr(args, "conf"):
                setattr(args, "conf", float(conf))
        except Exception:
            # Best-effort only; do not fail inference because of arg wiring.
            pass

        # Set image each request (demo). For performance, you can cache features by image hash.
        self._predictor.set_image(image_rgb)

        # Ultralytics predictor returns Results list-like.
        results = self._predictor(text=texts)
        if not results:
            return {"instances": [], "meta": {"conf": conf}}

        r0 = results[0]
        instances: list[dict[str, Any]] = []

        masks = getattr(r0, "masks", None)
        boxes = getattr(r0, "boxes", None)

        if masks is None or masks.data is None:
            return {"instances": [], "meta": {"conf": conf, "texts": texts, "mask_count": 0}}

        mask_data = masks.data
        # masks.data is typically torch tensor [N,H,W]
        try:
            mask_np = mask_data.detach().cpu().numpy()
        except Exception:
            mask_np = np.asarray(mask_data)

        # Boxes may be missing for text prompts; keep optional.
        box_xyxy = None
        if boxes is not None and getattr(boxes, "xyxy", None) is not None:
            try:
                box_xyxy = boxes.xyxy.detach().cpu().numpy()
            except Exception:
                box_xyxy = np.asarray(boxes.xyxy)

        kept = 0
        for i in range(mask_np.shape[0]):
            m = mask_np[i]
            polys = _mask_to_polygons(m, min_area=int(min_area))
            inst: dict[str, Any] = {
                "polygons": polys,
            }
            if box_xyxy is not None and i < box_xyxy.shape[0]:
                x1, y1, x2, y2 = [float(v) for v in box_xyxy[i].tolist()]
                inst["box_xyxy"] = [x1, y1, x2, y2]
            instances.append(inst)
            if polys:
                kept += 1

        return {
            "instances": instances,
            "meta": {
                "conf": conf,
                "texts": texts,
                "mask_count": int(mask_np.shape[0]),
                "kept_count": int(kept),
                "min_area": int(min_area),
            },
        }

    def segment_from_boxes(
        self,
        image_rgb: np.ndarray,
        boxes_xyxy: list[list[float]],
        conf: float,
        min_area: int,
    ) -> dict[str, Any]:
        """
        Use SAM3 with box prompts to generate segmentation polygons.
        This is best-effort because SAM3 predictor prompt API may vary by Ultralytics version.
        """
        if not self._predictor or not self._ready:
            raise RuntimeError(self._error or "SAM3 not ready")

        # Per-request confidence threshold.
        try:
            args = getattr(self._predictor, "args", None)
            if args is not None and hasattr(args, "conf"):
                setattr(args, "conf", float(conf))
        except Exception:
            pass

        self._predictor.set_image(image_rgb)

        # Try different kwarg names across Ultralytics prompt APIs.
        # Note: we pass boxes as a numpy array (N,4) in xyxy image space.
        b = np.asarray(boxes_xyxy, dtype=np.float32)
        call_errors: list[str] = []
        results = None
        for key in ("bboxes", "boxes", "box"):
            try:
                results = self._predictor(**{key: b})
                break
            except TypeError as e:
                call_errors.append(f"{key}: {e}")
            except Exception as e:
                # Other runtime errors should bubble up with context.
                raise RuntimeError(f"SAM3 box-prompt inference failed: {e}") from e

        if results is None:
            raise RuntimeError(
                "SAM3 predictor does not support box prompts in this environment. "
                f"Tried keys={['bboxes','boxes','box']}. Errors={call_errors}"
            )

        if not results:
            return {"instances": [], "meta": {"conf": conf, "mask_count": 0}}

        r0 = results[0]
        masks = getattr(r0, "masks", None)
        if masks is None or masks.data is None:
            return {"instances": [], "meta": {"conf": conf, "mask_count": 0}}

        try:
            mask_np = masks.data.detach().cpu().numpy()
        except Exception:
            mask_np = np.asarray(masks.data)

        instances: list[dict[str, Any]] = []
        kept = 0
        for i in range(mask_np.shape[0]):
            m = mask_np[i]
            polys = _mask_to_polygons(m, min_area=int(min_area))
            inst: dict[str, Any] = {"polygons": polys}
            if i < len(boxes_xyxy):
                inst["box_xyxy"] = [float(v) for v in boxes_xyxy[i]]
            instances.append(inst)
            if polys:
                kept += 1

        return {
            "instances": instances,
            "meta": {
                "conf": conf,
                "mask_count": int(mask_np.shape[0]),
                "kept_count": int(kept),
                "min_area": int(min_area),
            },
        }


app = FastAPI(title="SAM3 Demo API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sam3 = Sam3Service()


@app.on_event("startup")
def _startup() -> None:
    sam3.setup()


@app.get("/api/ready")
def ready() -> dict[str, Any]:
    return {
        "ready": sam3.ready,
        "device": sam3.device,
        "error": sam3.error,
        "yolo_ready": sam3.yolo_ready,
        "yolo_error": sam3.yolo_error,
    }


@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    text: str = Form("person"),
    conf: float = Form(0.25),
    min_area: int = Form(32),
    detector: str = Form("sam3_text"),
    yolo_conf: float = Form(0.25),
    yolo_pad: float = Form(0.08),
) -> dict[str, Any]:
    if not sam3.ready:
        raise HTTPException(status_code=503, detail=sam3.error or "SAM3 not ready")

    t0 = _now_ms()
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        image_rgb = _load_image(data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    # Parse comma-separated prompts.
    texts = [t.strip() for t in text.split(",") if t.strip()]
    if not texts:
        raise HTTPException(status_code=400, detail="Missing text prompts")

    try:
        det = (detector or "sam3_text").strip().lower()
        if det in ("yolo_sam3", "yolo+sam3", "yolo"):
            if not sam3.yolo_ready:
                raise RuntimeError(sam3.yolo_error or "YOLO not ready")
            boxes = sam3.detect_yolo_boxes(image_rgb=image_rgb, conf=float(yolo_conf))
            h, w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
            pad = float(yolo_pad)
            boxes = [_pad_box_xyxy(b, w=w, h=h, pad_ratio=pad) for b in boxes]
            out = sam3.segment_from_boxes(
                image_rgb=image_rgb,
                boxes_xyxy=boxes,
                conf=float(conf),
                min_area=int(min_area),
            )
            out["meta"]["detector"] = "yolo_sam3"
            out["meta"]["yolo_conf"] = float(yolo_conf)
            out["meta"]["yolo_pad"] = float(yolo_pad)
        else:
            out = sam3.detect_text(
                image_rgb=image_rgb, texts=texts, conf=float(conf), min_area=int(min_area)
            )
            out["meta"]["detector"] = "sam3_text"
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    out["meta"]["latency_ms"] = _now_ms() - t0
    out["meta"]["image"] = {"width": int(image_rgb.shape[1]), "height": int(image_rgb.shape[0])}
    return out

