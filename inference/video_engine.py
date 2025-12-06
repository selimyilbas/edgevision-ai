
import cv2
import threading
import queue
import time
import numpy as np

from .detector import Detector


# ---------------------------------------------------------------------
# Minimal ByteTrack-like Tracker (lightweight)
# ---------------------------------------------------------------------
class SimpleTracker:
    def __init__(self, max_lost=20):
        self.next_id = 0
        self.tracks = {}
        self.max_lost = max_lost

    def update(self, detections):
        updated_tracks = {}

        det_boxes = np.array([d[:4] for d in detections])
        det_scores = np.array([d[4] for d in detections])
        det_classes = np.array([d[5] for d in detections])

        # If no tracks exist → initialize all detections
        if len(self.tracks) == 0:
            for i in range(len(detections)):
                updated_tracks[self.next_id] = {
                    "bbox": det_boxes[i],
                    "score": det_scores[i],
                    "class": int(det_classes[i]),
                    "lost": 0,
                }
                self.next_id += 1
            self.tracks = updated_tracks
            return self.tracks

        # Match detections to existing tracks via IoU
        for tid, track in self.tracks.items():
            best_iou = 0
            best_det = None
            best_idx = None

            for i, box in enumerate(det_boxes):
                iou = self._iou(track["bbox"], box)
                if iou > best_iou:
                    best_iou = iou
                    best_det = box
                    best_idx = i

            # IoU threshold
            if best_iou >= 0.3:
                updated_tracks[tid] = {
                    "bbox": best_det,
                    "score": det_scores[best_idx],
                    "class": int(det_classes[best_idx]),
                    "lost": 0,
                }
                det_boxes = np.delete(det_boxes, best_idx, 0)
                det_scores = np.delete(det_scores, best_idx, 0)
                det_classes = np.delete(det_classes, best_idx, 0)
            else:
                # Track is lost
                track["lost"] += 1
                if track["lost"] < self.max_lost:
                    updated_tracks[tid] = track

        # Remaining detections → new tracks
        for i in range(len(det_boxes)):
            updated_tracks[self.next_id] = {
                "bbox": det_boxes[i],
                "score": det_scores[i],
                "class": int(det_classes[i]),
                "lost": 0,
            }
            self.next_id += 1

        self.tracks = updated_tracks
        return self.tracks

    @staticmethod
    def _iou(a, b):
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        areaA = (a[2] - a[0]) * (a[3] - a[1])
        areaB = (b[2] - b[0]) * (b[3] - b[1])
        return inter / (areaA + areaB - inter + 1e-6)


# ---------------------------------------------------------------------
# Video Engine
# ---------------------------------------------------------------------
class VideoEngine:
    def __init__(self, detector: Detector, tracker=None, detect_every=5):
        self.detector = detector
        self.tracker = tracker if tracker else SimpleTracker()
        self.detect_every = detect_every

        # Multi-threaded queues
        self.frame_q = queue.Queue(maxsize=5)
        self.det_q = queue.Queue(maxsize=5)

    # ------------------------------------------------------------
    # Thread A → Capture video frames
    # ------------------------------------------------------------
    def _capture_thread(self, source):
        cap = cv2.VideoCapture(source)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if not self.frame_q.full():
                self.frame_q.put(frame)

        cap.release()

    # ------------------------------------------------------------
    # Thread B → Detector + Tracker + Fusion logic
    # ------------------------------------------------------------
    def _inference_thread(self):
        frame_count = 0
        tracks = {}

        while True:
            frame = self.frame_q.get()
            if frame is None:
                break

            h, w = frame.shape[:2]

            if frame_count % self.detect_every == 0:
                boxes, scores, cls, t = self.detector(frame)

                detections = []
                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes[i]
                    detections.append([x1, y1, x2, y2, float(scores[i]), int(cls[i])])

                tracks = self.tracker.update(detections)

            # Push results to visualization thread
            if not self.det_q.full():
                self.det_q.put((frame, tracks))

            frame_count += 1

    # ------------------------------------------------------------
    # Thread C → Visualizer
    # ------------------------------------------------------------
    def _visualize_thread(self):
        while True:
            frame, tracks = self.det_q.get()
            if frame is None:
                break

            # Draw tracks
            for tid, t in tracks.items():
                x1, y1, x2, y2 = map(int, t["bbox"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 0), 2)
                cv2.putText(frame, f"ID {tid}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 180, 0), 2)

            cv2.imshow("Video Engine", frame)
            if cv2.waitKey(1) == ord("q"):
                break

    # ------------------------------------------------------------
    # PUBLIC METHOD TO START ENGINE
    # ------------------------------------------------------------
    def run(self, video_source=0):
        print("🎬 Starting Video Engine...")

        t1 = threading.Thread(target=self._capture_thread, args=(video_source,), daemon=True)
        t2 = threading.Thread(target=self._inference_thread, daemon=True)
        t3 = threading.Thread(target=self._visualize_thread, daemon=True)

        t1.start()
        t2.start()
        t3.start()

        t1.join()
        t2.join()
        t3.join()

        cv2.destroyAllWindows()
