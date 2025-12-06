
import pytest
import numpy as np
import cv2
import os

from inference.onnx_infer import ONNXDetector


MODEL_PATH = "models/best.onnx"
TEST_IMAGE = "test.jpg"


# ============================================================
# BASIC MODEL LOAD TEST
# ============================================================

def test_model_file_exists():
    assert os.path.exists(MODEL_PATH), "ONNX model missing."


def test_detector_initializes():
    det = ONNXDetector(MODEL_PATH)
    assert det.session is not None
    assert det.input_name is not None
    assert det.img_size[0] > 0 and det.img_size[1] > 0


# ============================================================
# SHAPE VALIDATION TEST
# ============================================================

def test_model_output_shape():
    det = ONNXDetector(MODEL_PATH)

    img = np.random.randint(0, 255, (720, 720, 3), dtype=np.uint8)
    inp = det.preprocess(img)

    outputs = det.session.run(None, {det.input_name: inp})[0]

    # Expected YOLO-shape = (1, 84, N)
    assert outputs.ndim == 3
    assert outputs.shape[1] == 84
    assert outputs.shape[0] == 1


# ============================================================
# PREPROCESS CONSISTENCY TEST
# ============================================================

def test_preprocess_output_range():
    det = ONNXDetector(MODEL_PATH)

    img = np.zeros((640, 640, 3), dtype=np.uint8)
    inp = det.preprocess(img)

    # Float32, normalized [0,1]
    assert inp.dtype == np.float32
    assert inp.min() >= 0.0
    assert inp.max() <= 1.0


# ============================================================
# INFERENCE TEST WITH REAL IMAGE
# ============================================================

def test_inference_runs():
    assert os.path.exists(TEST_IMAGE), "Test image missing."

    det = ONNXDetector(MODEL_PATH)
    img = cv2.imread(TEST_IMAGE)

    boxes, scores, classes, t = det.predict(img)

    assert isinstance(boxes, list)
    assert isinstance(scores, list)
    assert isinstance(classes, list)
    assert t > 0, "Inference time must be positive."


# ============================================================
# INVALID IMAGE TEST
# ============================================================

def test_invalid_image():
    det = ONNXDetector(MODEL_PATH)

    with pytest.raises(RuntimeError):
        det.predict(None)  # invalid img


# ============================================================
# BATCH INFERENCE (SIMULATED)
# ============================================================

def test_batch_inputs_simulated():
    det = ONNXDetector(MODEL_PATH)

    img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    inp1 = det.preprocess(img)
    inp2 = det.preprocess(img)

    batch = np.concatenate([inp1, inp2], axis=0)

    outputs = det.session.run(None, {det.input_name: batch})[0]

    # Expect batch dimension expanded
    assert outputs.shape[0] == 2


# ============================================================
# WARM-UP TEST
# ============================================================

def test_detector_warmup():
    det = ONNXDetector(MODEL_PATH)

    img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    # First inference
    _, _, _, t1 = det.predict(img)

    # Second inference (should be faster normally)
    _, _, _, t2 = det.predict(img)

    assert t2 <= t1 * 1.5  # warm-up reduces slow start


# ============================================================
# OUTPUT VALUE VALIDATION
# ============================================================

def test_scores_between_0_and_1():
    det = ONNXDetector(MODEL_PATH)

    img = np.random.randint(0, 255, (720, 720, 3), dtype=np.uint8)
    boxes, scores, cls, t = det.predict(img)

    for s in scores:
        assert 0.0 <= s <= 1.0
