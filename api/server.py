import base64
import time
import uvicorn
import psutil
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import numpy as np
import cv2
import threading

from inference.detector import Detector
from monitoring.fps_meter import FPSMeter
from monitoring.logger import get_logger

app = FastAPI(title="EdgeVision AI Inference Server", version="1.0")

logger = get_logger("api")

# -------------------------------
# Load Model (Choose Backend)
# -------------------------------
BACKEND = "onnxruntime"   # fallback for macOS; TRT on Linux GPU
MODEL_PATH = "models/model.onnx"

detector = Detector(
    backend=BACKEND,
    model_path=MODEL_PATH,
    conf_thres=0.25,
    iou_thres=0.45
)

# Warm-up
dummy = np.zeros((640, 640, 3), dtype=np.uint8)
_ = detector(dummy)

inference_lock = threading.Lock()
fps = FPSMeter(window=60)


# -------------------------------
# Request Schemas
# -------------------------------

class ImagePayload(BaseModel):
    image_base64: str


# -------------------------------
# Utility: Decode Base64 → BGR
# -------------------------------

def decode_base64_image(b64: str):
    try:
        img_bytes = base64.b64decode(b64)
        img_array = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        logger.error(f"Base64 decode failed: {e}")
        return None


# -------------------------------
# /health endpoint
# -------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "backend": BACKEND}


# -------------------------------
# /detect endpoint (base64)
# -------------------------------

@app.post("/detect")
def detect(payload: ImagePayload):
    img = decode_base64_image(payload.image_base64)
    if img is None:
        return JSONResponse(status_code=400, content={"error": "Invalid image"})

    start = time.time()

    with inference_lock:
        detections = detector(img)

    latency = (time.time() - start) * 1000
    fps.update()

    logger.info(f"Detection request — {len(detections)} objects — {latency:.2f} ms")

    return {
        "latency_ms": latency,
        "fps": fps.fps,
        "num_detections": len(detections),
        "detections": [
            {
                "bbox": det["bbox"],
                "score": float(det["score"]),
                "class_id": int(det["class"])
            }
            for det in detections
        ]
    }


# -------------------------------
# /detect_file endpoint (multipart)
# -------------------------------

@app.post("/detect_file")
async def detect_file(file: UploadFile = File(...)):
    content = await file.read()
    np_arr = np.frombuffer(content, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        return JSONResponse(status_code=400, content={"error": "Invalid image file"})

    start = time.time()

    with inference_lock:
        detections = detector(img)

    latency = (time.time() - start) * 1000
    fps.update()

    logger.info(f"[FILE] {file.filename} — {len(detections)} objects — {latency:.2f} ms")

    return {
        "latency_ms": latency,
        "fps": fps.fps,
        "num_detections": len(detections),
        "detections": [
            {
                "bbox": det["bbox"],
                "score": float(det["score"]),
                "class_id": int(det["class"])
            }
            for det in detections
        ]
    }


# -------------------------------
# /metrics endpoint
# -------------------------------

@app.get("/metrics")
def metrics():
    process = psutil.Process()
    mem = process.memory_info().rss / (1024 ** 2)

    return {
        "backend": detector.backend,
        "fps": fps.fps,
        "cpu_percent": psutil.cpu_percent(),
        "memory_mb": mem,
    }


# -------------------------------
# Run (local)
# -------------------------------
if __name__ == "__main__":
    uvicorn.run("api.server:app", host="0.0.0.0", port=8000, reload=False)

