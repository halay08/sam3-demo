FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime

WORKDIR /app

# Cài libs runtime tối thiểu (opencv-headless cần một số deps hệ thống).
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    libgl1 \
    libglib2.0-0 \
  && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Download SAM3 weights during build.
# Khuyen nghi: dung BuildKit secret de KHONG ghi token vao image layer history.
# Cach build:
#   DOCKER_BUILDKIT=1 docker build --secret id=hf_token,env=HF_TOKEN -t sam3-demo-api:latest .
#
# Fallback (KHONG khuyen nghi): dung build-arg HF_TOKEN se bi lo trong image history:
#   docker build --build-arg HF_TOKEN=... -t sam3-demo-api:latest .
ARG HF_TOKEN=""
RUN mkdir -p /app/checkpoints

# Copy optional fine-tuned YOLO weights (place under ./checkpoints/).
# Copying BEFORE SAM3 download ensures the downloaded /app/checkpoints/sam3.pt
# always wins (avoid accidental overwrite if your folder also contains sam3.pt).
COPY checkpoints/ /app/checkpoints/

RUN --mount=type=secret,id=hf_token \
  python - <<'PY'
import os
from huggingface_hub import hf_hub_download

# Giảm size image: đẩy HF cache vào /tmp rồi xoá sau khi copy checkpoint.
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("HF_HUB_CACHE", "/tmp/hf/hub")

token_path = "/run/secrets/hf_token"
try:
    token = open(token_path, "r").read().strip()
except Exception:
    token = ""

if not token:
    token = (os.getenv("HF_TOKEN") or "").strip()
if not token:
    raise SystemExit("HF token is missing (prefer --secret id=hf_token,env=HF_TOKEN)")

p = hf_hub_download(repo_id="facebook/sam3", filename="sam3.pt", token=token)
dst = "/app/checkpoints/sam3.pt"
import shutil

shutil.copy2(p, dst)
print("Downloaded sam3.pt to", dst)

# Cleanup cache để tránh layer /root/.cache/huggingface làm image phình + dễ full disk khi pull.
import shutil as _shutil
_shutil.rmtree("/tmp/hf", ignore_errors=True)
_shutil.rmtree("/root/.cache/huggingface", ignore_errors=True)
PY

COPY app /app/app

ENV PYTHONUNBUFFERED=1
ENV HOST=0.0.0.0
ENV PORT=8000
ENV YOLO_CONFIG_DIR=/tmp/Ultralytics

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

