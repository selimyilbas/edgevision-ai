import onnxruntime as ort
import numpy as np
import cv2
import time
import argparse
import os


class ONNXDetector:
    def __init__(self, model_path: str, providers=None, conf_thresh=0.25, iou_thresh=0.45):
        if providers is None:
            providers = ["CPUExecutionProvider"]

        self.model_path = model_path
        self.session = ort.InferenceSession(model_path, providers=providers)

        self.input_name = self.session.get_inputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        self.img_size = (input_shape[2], input_shape[3])

        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

        print(f"🚀 Loaded ONNX model: {model_path}")
        print(f"⚙️ Providers: {providers}")

    # ----------------------------------------
    # Preprocess
    # ----------------------------------------
    def preprocess(self, img):
        img_resized = cv2.resize(img, self.img_size)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_norm = img_rgb.astype(np.float32) / 255.0
        img_transposed = np.transpose(img_norm, (2, 0, 1))
        img_input = np.expand_dims(img_transposed, 0)
        return img_input

    # ----------------------------------------
    # IOU + NMS
    # ----------------------------------------
    def compute_iou(self, box1, boxes2):
        x1, y1, x2, y2 = box1
        x1_r, y1_r, x2_r, y2_r = boxes2[:, 0], boxes2[:, 1], boxes2[:, 2], boxes2[:, 3]

        xi1 = np.maximum(x1, x1_r)
        yi1 = np.maximum(y1, y1_r)
        xi2 = np.minimum(x2, x2_r)
        yi2 = np.minimum(y2, y2_r)

        inter_area = np.maximum(0, xi2 - xi1) * np.maximum(0, yi2 - yi1)
        box1_area = (x2 - x1) * (y2 - y1)
        boxes2_area = (x2_r - x1_r) * (y2_r - y1_r)

        return inter_area / (box1_area + boxes2_area - inter_area + 1e-6)

    def nms(self, boxes, scores):
        idxs = scores.argsort()[::-1]
        keep = []

        while len(idxs) > 0:
            i = idxs[0]
            keep.append(i)
            if len(idxs) == 1:
                break

            rest = idxs[1:]
            ious = self.compute_iou(boxes[i], boxes[rest])
            idxs = rest[ious < self.iou_thresh]

        return keep

    # ----------------------------------------
    # Prediction
    # ----------------------------------------
    def predict(self, img):
        h0, w0 = img.shape[:2]

        img_input = self.preprocess(img)
        start = time.time()

        outputs = self.session.run(None, {self.input_name: img_input})
        infer_time = (time.time() - start) * 1000

        preds = outputs[0]  # (1, 84, 8400)

        # Convert to (8400, 84)
        preds = np.squeeze(preds, 0).T

        # YOLO decode:
        boxes = preds[:, 0:4]
        scores = preds[:, 4:].max(axis=1)
        class_ids = preds[:, 4:].argmax(axis=1)

        mask = scores > self.conf_thresh
        boxes = boxes[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        keep = self.nms(boxes, scores)

        final_boxes = boxes[keep]
        final_scores = scores[keep]
        final_classes = class_ids[keep]

        # xywh → xyxy scale
        final_boxes_xyxy = []
        for x, y, w, h in final_boxes:
            x1 = int((x - w / 2) * w0 / self.img_size[0])
            y1 = int((y - h / 2) * h0 / self.img_size[1])
            x2 = int((x + w / 2) * w0 / self.img_size[0])
            y2 = int((y + h / 2) * h0 / self.img_size[1])
            final_boxes_xyxy.append([x1, y1, x2, y2])

        return final_boxes_xyxy, final_scores, final_classes, infer_time


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/best.onnx")
    parser.add_argument("--image", type=str, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(f"❌ ONNX model not found: {args.model}")

    img = cv2.imread(args.image)
    if img is None:
        raise RuntimeError(f"❌ Image not found: {args.image}")

    detector = ONNXDetector(args.model)

    boxes, scores, cls_ids, t = detector.predict(img)

    print("\n🎯 Inference Results")
    print("-------------------------")
    print(f"Detections: {len(boxes)}")
    print(f"Inference Time: {t:.2f} ms")

    for i in range(len(boxes)):
        print(f"Box: {boxes[i]}, Score: {scores[i]:.2f}, Class: {cls_ids[i]}")
