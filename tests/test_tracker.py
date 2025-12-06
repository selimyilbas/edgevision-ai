import pytest
import numpy as np

from inference.tracker import MultiObjectTracker, iou


# ============================================================
# IoU FUNCTION TESTS
# ============================================================

def test_iou_basic():
    boxA = [0, 0, 100, 100]
    boxB = [50, 50, 150, 150]

    result = iou(boxA, boxB)
    expected = 0.142857  # manually computed

    assert abs(result - expected) < 1e-3


def test_iou_no_overlap():
    boxA = [0, 0, 50, 50]
    boxB = [60, 60, 100, 100]

    assert iou(boxA, boxB) == 0.0


# ============================================================
# TRACKER INITIALIZATION
# ============================================================

def test_tracker_initial_state():
    tracker = MultiObjectTracker()

    assert tracker.get_num_active_tracks() == 0
    assert tracker.last_update_time is None


# ============================================================
# TRACK CREATION FROM DETECTIONS
# ============================================================

def test_tracker_creates_tracks_from_detections():
    tracker = MultiObjectTracker(min_hits=1)

    detections = [
        [10, 10, 50, 50, 0.9, 0],   # bbox + score + class
        [100, 100, 150, 150, 0.95, 1]
    ]

    tracks = tracker.update(detections)

    assert len(tracks) == 2
    assert tracker.get_num_active_tracks() == 2

    # Track IDs should be unique
    ids = {t["track_id"] for t in tracks}
    assert len(ids) == 2


# ============================================================
# MATCHING LOGIC (IoU-based)
# ============================================================

def test_tracker_matches_existing_tracks():
    tracker = MultiObjectTracker(min_hits=1)

    # First frame
    detections_frame_1 = [
        [10, 10, 50, 50, 0.9, 0]
    ]
    tracker.update(detections_frame_1)

    # Second frame (same object moved slightly)
    detections_frame_2 = [
        [12, 12, 52, 52, 0.92, 0]
    ]

    tracks = tracker.update(detections_frame_2)

    assert len(tracks) == 1
    assert tracks[0]["track_id"] == 1  # same ID persists


# ============================================================
# TRACK DELETION VIA max_age
# ============================================================

def test_tracker_drops_lost_tracks():
    tracker = MultiObjectTracker(max_age=2, min_hits=1)

    # Create a track
    tracker.update([[10, 10, 50, 50, 0.9, 0]])

    # No detections for 3 frames → must be removed
    tracker.update([])
    tracker.update([])
    tracker.update([])

    assert tracker.get_num_active_tracks() == 0


# ============================================================
# MULTI-OBJECT MATCHING
# ============================================================

def test_multi_object_assignment():
    tracker = MultiObjectTracker(min_hits=1)

    frame1 = [
        [10, 10, 50, 50, 0.95, 0],
        [200, 200, 260, 260, 0.88, 1]
    ]

    frame2 = [
        [12, 12, 52, 52, 0.96, 0],       # matches track 1
        [202, 202, 262, 262, 0.87, 1]    # matches track 2
    ]

    tracker.update(frame1)
    tracks = tracker.update(frame2)

    assert len(tracks) == 2
    assert tracks[0]["track_id"] in {1, 2}
    assert tracks[1]["track_id"] in {1, 2}


# ============================================================
# DRIFT DETECTION (IoU < threshold → new track)
# ============================================================

def test_drift_creates_new_track():
    tracker = MultiObjectTracker(iou_thresh=0.3, min_hits=1)

    tracker.update([[10, 10, 50, 50, 0.9, 0]])

    # Drifted detection far away (IoU=0)
    tracks = tracker.update([[200, 200, 250, 250, 0.95, 0]])

    assert len(tracks) == 2    # old track + new track


# ============================================================
# SCORE THRESHOLD
# ============================================================

def test_low_score_detection_ignored():
    tracker = MultiObjectTracker(score_thresh=0.5, min_hits=1)

    detections = [
        [10, 10, 50, 50, 0.2, 0]  # below threshold
    ]

    tracks = tracker.update(detections)

    # No track created
    assert len(tracks) == 0


# ============================================================
# min_hits LOGIC
# ============================================================

def test_min_hits_filtering():
    tracker = MultiObjectTracker(min_hits=3)

    # Frame 1 (hits=1)
    tracker.update([[10, 10, 50, 50, 0.9, 0]])
    assert len(tracker.update([])) == 0   # shouldn't output (hits < 3)

    # Frame 2 (hits=2)
    tracker.update([[11, 11, 51, 51, 0.9, 0]])
    assert len(tracker.update([])) == 0

    # Frame 3 (hits=3)
    out = tracker.update([[12, 12, 52, 52, 0.9, 0]])
    assert len(out) == 1     # now allowed


# ============================================================
# TRACKER LATENCY
# ============================================================

def test_tracker_latency_updates():
    tracker = MultiObjectTracker(min_hits=1)

    tracker.update([[20, 20, 40, 40, 0.9, 0]])

    assert tracker.get_last_latency_ms() > 0
