
import numpy as np


class FusionEngine:
    """
    Fusion module that combines:
      - Detector bounding boxes
      - Tracker bounding boxes
    using IoU + drift detection + smoothing.
    """

    def __init__(self, drift_iou_thresh=0.5, smooth_factor=0.6):
        self.drift_iou_thresh = drift_iou_thresh
        self.smooth_factor = smooth_factor

    # -----------------------------------------------------------
    # IoU hesaplama
    # -----------------------------------------------------------
    @staticmethod
    def iou(box_a, box_b):
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)

        areaA = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        areaB = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

        return inter / (areaA + areaB - inter + 1e-6)

    # -----------------------------------------------------------
    # BBox smoothing (EMA – Exponential Moving Average)
    # -----------------------------------------------------------
    def smooth_bbox(self, prev_bbox, new_bbox):
        return [
            prev_bbox[i] * self.smooth_factor + new_bbox[i] * (1 - self.smooth_factor)
            for i in range(4)
        ]

    # -----------------------------------------------------------
    # Fusion logic
    # -----------------------------------------------------------
    def fuse(self, dets, tracks):
        """
        dets: list of detector outputs -> [x1, y1, x2, y2, score, class]
        tracks: dict of tracker outputs -> {id: {bbox, score, class}}

        Returns:
            fused_tracks: dict with same format as tracker but corrected
        """
        fused = {}

        # Eğer tracker boşsa → tüm sonuçlar detector’dan gelir
        if len(tracks) == 0:
            for d in dets:
                fused[len(fused)] = {
                    "bbox": d[:4],
                    "score": d[4],
                    "class": d[5],
                    "lost": 0,
                }
            return fused

        # Tracker + Detector fusion
        for tid, trk in tracks.items():
            trk_box = trk["bbox"]

            # En iyi matching detector bbox’u bul
            best_iou = 0
            best_det = None

            for d in dets:
                det_box = d[:4]
                iou_val = self.iou(trk_box, det_box)

                if iou_val > best_iou:
                    best_iou = iou_val
                    best_det = d

            # -------------------------------------------------------
            # DRIFT detection
            # -------------------------------------------------------
            if best_det is None or best_iou < self.drift_iou_thresh:
                # Drift → tracker yanlış gidiyor → detector’a güven
                fused[tid] = {
                    "bbox": trk_box,  # eski bbox korunur ama "lost" artmaz
                    "score": trk["score"],
                    "class": trk["class"],
                    "lost": trk.get("lost", 0),
                }
                continue

            # -------------------------------------------------------
            # Smoothing + fusion scoring
            # -------------------------------------------------------
            det_box = best_det[:4]

            smooth_box = self.smooth_bbox(trk_box, det_box)

            fused[tid] = {
                "bbox": smooth_box,
                "score": float((trk["score"] + best_det[4]) / 2),  # skor birleştirme
                "class": trk["class"],
                "lost": 0,
            }

        return fused
