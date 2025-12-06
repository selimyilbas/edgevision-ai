import pytest
import os
import importlib.util
from unittest.mock import MagicMock, patch


ENGINE_PATH = "models/model_fp16.engine"
BUILD_SCRIPT = "optimization/build_trt_engine.py"


# ============================================================
# 1. TensorRT modülü mevcut değilse test graceful fail vermeli
# ============================================================

def test_tensorrt_not_installed():
    spec = importlib.util.find_spec("tensorrt")
    assert spec is None, "TensorRT should not be installed on macOS. Test assumes mock."


# ============================================================
# 2. build_trt_engine.py import edilebiliyor mu?
# ============================================================

def test_build_script_exists():
    assert os.path.exists(BUILD_SCRIPT), "❌ build_trt_engine.py file missing."


def test_build_trt_engine_import():
    try:
        import optimization.build_trt_engine as bte
    except Exception as e:
        pytest.fail(f"❌ build_trt_engine.py could not be imported: {e}")


# ============================================================
# 3. TensorRT engine loader mock testi
# ============================================================

def mock_trt_engine_loader(path):
    """Mock TensorRT engine loader"""
    if not os.path.exists(path):
        raise FileNotFoundError("Engine file missing.")
    return {"engine": "mock_trt_engine", "path": path}


def test_mock_trt_engine_loader_success(tmp_path):
    # create dummy engine file
    engine_file = tmp_path / "dummy.engine"
    engine_file.write_bytes(b"TEST")

    engine = mock_trt_engine_loader(str(engine_file))

    assert engine["engine"] == "mock_trt_engine"
    assert engine["path"] == str(engine_file)


def test_mock_trt_engine_loader_missing():
    with pytest.raises(FileNotFoundError):
        mock_trt_engine_loader("nonexistent.engine")


# ============================================================
# 4. Detector fallback logic: TRT yoksa ONNX Runtime kullanılmalı
# ============================================================

def test_detector_tensorrt_fallback():
    with patch("inference.detector.Detector") as MockDetector:
        instance = MockDetector.return_value

        # simulate TRT backend request
        instance.backend = "tensorrt"

        # simulate TRT import failure
        with patch("importlib.util.find_spec", return_value=None):
            from inference.detector import Detector
            det = Detector(backend="tensorrt", model_path="models/best.onnx")

            # must fallback to ONNX Runtime
            assert det.backend in ["ort", "onnxruntime"], \
                "❌ TensorRT not available — Detector must fallback to ORT."


# ============================================================
# 5. Engine builder mock pipeline
# ============================================================

def test_build_trt_engine_mock():
    """Simulate TensorRT engine build without GPU."""
    with patch("optimization.build_trt_engine.trt") as mock_trt:
        mock_builder = MagicMock()
        mock_logger = MagicMock()
        mock_network = MagicMock()

        # assign mocks
        mock_trt.Builder.return_value = mock_builder
        mock_trt.Logger.return_value = mock_logger
        mock_builder.create_network.return_value = mock_network

        import optimization.build_trt_engine as bte

        try:
            bte.build_trt_engine(
                onnx_path="models/best.onnx",
                engine_path="models/mock.engine",
                fp16=True,
                int8=False,
            )
        except Exception:
            pytest.fail("Mocked TensorRT build should not raise exceptions.")

        assert True  # pipeline survived

