import cv2
import numpy as np
import time
from collections import deque


# -------------------------------------------------------------
# Colors for bounding boxes
# -------------------------------------------------------------
def get_color(idx):
    """Generate consistent, visually distinct colors."""
    np.random.seed(idx)
    color = np.random.randint(50, 255, size=3).tolist()
    return (int(color[0]), int(color[1]), int(color[2]))


# -------------------------------------------------------------
# Letterbox (same as YOLO letterboxing)
# -------------------------------------------------------------
def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """
    Resizes image with unchanged aspect ratio using padding.
    Returns resized_img, ratio, padding.
    """
    shape = img.shape[:2]  # h, w

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))

    resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]

    dw /= 2
    dh /= 2

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=color
    )

    return padded, r, (dw, dh)


# -------------------------------------------------------------
# Scale bounding boxes back to original image
# -------------------------------------------------------------
def scale_boxes(boxes, ratio, pad):
    """Scale predicted boxes from letterboxed size back to original size."""

    scaled_boxes = []
    for x1, y1, x2, y2 in boxes:
        x1 = (x1 - pad[0]) / ratio
        y1 = (y1 - pad[1]) / ratio
        x2 = (x2 - pad[0]) / ratio
        y2 = (y2 - pad[1]) / ratio
        scaled_boxes.append([int(x1), int(y1), int(x2), int(y2)])

    return scaled_boxes


# -------------------------------------------------------------
# Draw bounding boxes
# -------------------------------------------------------------
def draw_boxes(img, detections):
    """
    detections: list → [x1, y1, x2, y2, score, class]
    """
    for det in detections:
        x1, y1, x2, y2, score, cls = det

        color = get_color(int(cls))
        label = f"{cls}: {score:.2f}"

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            img, label, (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
        )
    return img


# -------------------------------------------------------------
# FPS Meter (moving average)
# -------------------------------------------------------------
class FPSMeter:
    def __init__(self, window=30):
        self.times = deque(maxlen=window)
        self.last_time = time.time()

    def update(self):
        now = time.time()
        dt = now - self.last_time
        self.last_time = now

        fps = 1.0 / dt if dt > 0 else 0
        self.times.append(fps)

    def get_fps(self):
        if len(self.times) == 0:
            return 0
        return sum(self.times) / len(self.times)


# -------------------------------------------------------------
# Latency Timer (ms)
# -------------------------------------------------------------
class Timer:
    def __init__(self):
        self.start_t = None
        self.end_t = None

    def start(self):
        self.start_t = time.time()

    def stop(self):
        self.end_t = time.time()

    def ms(self):
        return (self.end_t - self.start_t) * 1000.0


# -------------------------------------------------------------
# Non-Max Suppression (general purpose)
# -------------------------------------------------------------
def nms(boxes, scores, iou_thresh=0.45):
    if len(boxes) == 0:
        return []

    boxes = np.array(boxes)
    scores = np.array(scores)

    idxs = scores.argsort()[::-1]
    keep = []

    while len(idxs) > 0:
        current = idxs[0]
        keep.append(current)

        if len(idxs) == 1:
            break

        rest = idxs[1:]

        x1 = np.maximum(boxes[current][0], boxes[rest][:, 0])
        y1 = np.maximum(boxes[current][1], boxes[rest][:, 1])
        x2 = np.minimum(boxes[current][2], boxes[rest][:, 2])
        y2 = np.minimum(boxes[current][3], boxes[rest][:, 3])

        inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        areaA = (boxes[current][2] - boxes[current][0]) * (boxes[current][3] - boxes[current][1])
        areaB = (boxes[rest][:, 2] - boxes[rest][:, 0]) * (boxes[rest][:, 3] - boxes[rest][:, 1])

        iou = inter / (areaA + areaB - inter + 1e-6)

        idxs = rest[iou < iou_thresh]

    return keep

