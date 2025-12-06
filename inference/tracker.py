import numpy as np
import time
from dataclasses import dataclass
from typing import List, Optional, Dict, Any


# ============================================================
# Data Structures
# ============================================================

@dataclass
class Track:
    track_id: int
    bbox: List[float]      # [x1, y1, x2, y2]
    score: float
    cls: int
    age: int = 0           # total frames since created
    time_since_update: int = 0  # frames since last matched with a detection
    hits: int = 0          # how many times this track was updated with a detection
    lost: bool = False     # marked lost when > max_age


# ============================================================
# IoU utility
# ============================================================

def iou(boxA, boxB) -> float:
    """
    Compute IoU between two boxes: [x1, y1, x2, y2]
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0.0, xB - xA)
    inter_h = max(0.0, yB - yA)
    inter = inter_w * inter_h

    if inter == 0.0:
        return 0.0

    areaA = max(0.0, (boxA[2] - boxA[0])) * max(0.0, (boxA[3] - boxA[1]))
    areaB = max(0.0, (boxB[2] - boxB[0])) * max(0.0, (boxB[3] - boxB[1]))

    union = areaA + areaB - inter + 1e-6
    return float(inter / union)


# ============================================================
# Multi-Object Tracker (ByteTrack-like, IoU based)
# ============================================================

class MultiObjectTracker:
    """
    Simple but production-ready multi-object tracker.

    - Keeps persistent IDs
    - Greedy IoU matching (no external dependencies)
    - Age / max_age / min_hits logic (similar to SORT/ByteTrack ideas)
    - Can be called with or without detections:
        - update(detections)      # normal frame with detector
        - update([]) or update()  # tracking-only frame (no detections)

    Expected detection format per object:
        [x1, y1, x2, y2, score, cls]
    """

    def __init__(
        self,
        iou_thresh: float = 0.3,
        max_age: int = 30,
        min_hits: int = 3,
        score_thresh: float = 0.1
    ):
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        self.score_thresh = score_thresh

        self.tracks: List[Track] = []
        self._next_id: int = 1

        # Timing stats (for Part 6 / monitoring integration)
        self.last_update_time = None
        self.last_update_latency_ms = 0.0

    # --------------------------------------------------------
    # Core API
    # --------------------------------------------------------
    def update(self, detections: Optional[List[List[float]]] = None) -> List[Dict[str, Any]]:
        """
        Update tracker with current frame detections.

        Args:
            detections: list of [x1, y1, x2, y2, score, cls],
                        or None / [] if detector did not run.

        Returns:
            List of active tracks as dictionaries:
            {
                'track_id': int,
                'bbox': [x1, y1, x2, y2],
                'score': float,
                'cls': int,
                'age': int,
                'time_since_update': int
            }
        """
        start_t = time.time()

        if detections is None:
            detections = []

        # Filter low-confidence detections (ByteTrack style high score pool)
        detections = [
            det for det in detections
            if len(det) >= 6 and det[4] >= self.score_thresh
        ]

        # 1) Increase age and time_since_update
        for t in self.tracks:
            t.age += 1
            t.time_since_update += 1

        if len(detections) > 0 and len(self.tracks) > 0:
            # 2) Compute IoU matrix between existing tracks and new detections
            iou_matrix = self._compute_iou_matrix(detections)

            # 3) Greedy assignment (no scipy dependency)
            matches, unmatched_tracks, unmatched_dets = self._greedy_match(iou_matrix)
        else:
            matches = []
            unmatched_tracks = list(range(len(self.tracks)))
            unmatched_dets = list(range(len(detections)))

        # 4) Update matched tracks
        for track_idx, det_idx in matches:
            det = detections[det_idx]
            track = self.tracks[track_idx]

            bbox = det[0:4]
            score = float(det[4])
            cls = int(det[5])

            track.bbox = bbox
            track.score = score
            track.cls = cls
            track.time_since_update = 0
            track.hits += 1
            track.lost = False

        # 5) Mark unmatched tracks as potentially lost
        for track_idx in unmatched_tracks:
            track = self.tracks[track_idx]
            # already incremented time_since_update above
            if track.time_since_update > self.max_age:
                track.lost = True

        # 6) Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            det = detections[det_idx]
            bbox = det[0:4]
            score = float(det[4])
            cls = int(det[5])

            new_track = Track(
                track_id=self._next_id,
                bbox=bbox,
                score=score,
                cls=cls,
                age=1,
                time_since_update=0,
                hits=1,
                lost=False
            )
            self.tracks.append(new_track)
            self._next_id += 1

        # 7) Remove dead tracks
        self.tracks = [t for t in self.tracks if not t.lost]

        # 8) Prepare output (only sufficiently confirmed tracks if desired)
        outputs: List[Dict[str, Any]] = []
        for t in self.tracks:
            if t.hits >= self.min_hits or t.time_since_update == 0:
                outputs.append(
                    {
                        "track_id": t.track_id,
                        "bbox": [float(x) for x in t.bbox],
                        "score": float(t.score),
                        "cls": int(t.cls),
                        "age": int(t.age),
                        "time_since_update": int(t.time_since_update),
                    }
                )

        end_t = time.time()
        self.last_update_time = end_t
        self.last_update_latency_ms = (end_t - start_t) * 1000.0

        return outputs

    # --------------------------------------------------------
    # Internal utils
    # --------------------------------------------------------
    def _compute_iou_matrix(self, detections: List[List[float]]) -> np.ndarray:
        """
        IoU matrix: rows = tracks, cols = detections
        """
        num_tracks = len(self.tracks)
        num_dets = len(detections)

        iou_matrix = np.zeros((num_tracks, num_dets), dtype=np.float32)

        for t_idx, track in enumerate(self.tracks):
            for d_idx, det in enumerate(detections):
                box_t = track.bbox
                box_d = det[0:4]
                iou_val = iou(box_t, box_d)
                iou_matrix[t_idx, d_idx] = iou_val

        return iou_matrix

    def _greedy_match(self, iou_matrix: np.ndarray):
        """
        Greedy IoU matching:
        - Always pick highest IoU pair (track, det)
        - If IoU < threshold → stop assigning that pair
        Returns:
            matches: list of (track_idx, det_idx)
            unmatched_tracks: list of track indices
            unmatched_dets: list of detection indices
        """
        if iou_matrix.size == 0:
            return [], list(range(len(self.tracks))), []

        num_tracks, num_dets = iou_matrix.shape

        # Flatten and sort by IoU (high to low)
        flat_indices = np.argsort(-iou_matrix, axis=None)
        matched_tracks = set()
        matched_dets = set()
        matches = []

        for flat_idx in flat_indices:
            t_idx = flat_idx // num_dets
            d_idx = flat_idx % num_dets

            if t_idx in matched_tracks or d_idx in matched_dets:
                continue

            iou_val = float(iou_matrix[t_idx, d_idx])
            if iou_val < self.iou_thresh:
                # remaining pairs will have even smaller IoU (sorted desc),
                # so we can break here
                continue

            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            matches.append((t_idx, d_idx))

        unmatched_tracks = [t for t in range(num_tracks) if t not in matched_tracks]
        unmatched_dets = [d for d in range(num_dets) if d not in matched_dets]

        return matches, unmatched_tracks, unmatched_dets

    # --------------------------------------------------------
    # Monitoring helpers
    # --------------------------------------------------------
    def get_last_latency_ms(self) -> float:
        """Return last update() latency in milliseconds."""
        return float(self.last_update_latency_ms)

    def get_num_active_tracks(self) -> int:
        """Return number of currently active (not lost) tracks."""
        return int(len(self.tracks))

