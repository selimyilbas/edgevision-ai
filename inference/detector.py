
import os
import time
import numpy as np
import cv2
import torch
import onnxruntime as ort

try:
    import tensorrt as trt
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False


class Detector:
    def __init__(self, backend="onnx", model_path=None,
                 conf_thresh=0.25, iou_thresh=0.45, img_size=640):

        self.backend = backend.lower()
        self.model_path = model_path
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.img_size = img_size

        if self.backend == "torch":
            self._load_torch_model()

        elif self.backend == "onnx":
            self._load_onnx_model()

        elif self.backend == "tensorrt":
            self._load_trt_model()

        else:
            raise ValueError("Invalid backend. Use torch / onnx / tensorrt.")

    # --------------------------------------------------------------------
    # BACKEND LOADERS
    # --------------------------------------------------------------------
    def _load_torch_model(self):
        self.model = torch.hub.load("ultralytics/yolov5", "custom", path=self.model_path)
        self.model.eval()
        print("🔥 PyTorch model loaded")

    def _load_onnx_model(self):
        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        print("🟦 ONNX model loaded:", self.model_path)

    def _load_trt_model(self):
        if not TRT_AVAILABLE:
            raise RuntimeError("TensorRT not available on this device.")

        TRT_LOGGER = trt.Logger(trt.Logger.INFO)

        with open(self.model_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())

        self.context = self.engine.create_execution_context()
        print("🚀 TensorRT engine loaded")

    # --------------------------------------------------------------------
    # PREPROCESSING
    # --------------------------------------------------------------------
    def preprocess(self, img):
        img_resized = cv2.resize(img, (self.img_size, self.img_size))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_norm = img_rgb.astype(np.float32) / 255.0
        img_trans = np.transpose(img_norm, (2, 0, 1))
        img_input = np.expand_dims(img_trans, 0)

        return img_input

    # --------------------------------------------------------------------
    # POSTPROCESSING (NMS)
    # --------------------------------------------------------------------
    def nms(self, boxes, scores):
        idxs = np.argsort(scores)[::-1]
        keep = []

        while len(idxs) > 0:
            cur = idxs[0]
            keep.append(cur)

            if len(idxs) == 1:
                break

            rest = idxs[1:]
            ious = self._iou(boxes[cur], boxes[rest])
            idxs = rest[ious < self.iou_thresh]

        return keep

    def _iou(self, b1, b2):
        x1 = np.maximum(b1[0], b2[:, 0])
        y1 = np.maximum(b1[1], b2[:, 1])
        x2 = np.minimum(b1[2], b2[:, 2])
        y2 = np.minimum(b1[3], b2[:, 3])

        inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        a2 = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])
        return inter / (a1 + a2 - inter + 1e-6)

    # --------------------------------------------------------------------
    # INFERENCE: DISPATCH TO BACKENDS
    # --------------------------------------------------------------------
    def __call__(self, img):
        if self.backend == "torch":
            return self._infer_torch(img)
        elif self.backend == "onnx":
            return self._infer_onnx(img)
        elif self.backend == "tensorrt":
            return self._infer_trt(img)

    # ------------------ TORCH BACKEND ------------------
    def _infer_torch(self, img):
        start = time.time()
        results = self.model(img)
        t = (time.time() - start) * 1000
        return results.xyxy[0].cpu().numpy(), t

    # ------------------ ONNX BACKEND ------------------
    def _infer_onnx(self, img):
        inp = self.preprocess(img)

        start = time.time()
        out = self.session.run(None, {self.input_name: inp})[0]
        t = (time.time() - start) * 1000

        out = out[0]        # (84,8400)
        boxes = out[:4].T   # (8400,4)
        scores = out[4:].max(axis=0)
        cls = out[4:].argmax(axis=0)

        mask = scores > self.conf_thresh
        boxes, scores, cls = boxes[mask], scores[mask], cls[mask]

        keep = self.nms(boxes, scores)
        return (boxes[keep], scores[keep], cls[keep], t)

    # ------------------ TENSORRT BACKEND ------------------
    def _infer_trt(self, img):
        raise NotImplementedError("TRT inference not implemented for this OS.")
