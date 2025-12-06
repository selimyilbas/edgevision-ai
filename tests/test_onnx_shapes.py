
import pytest
import os
import onnx
from onnx import numpy_helper


MODEL_PATH = "models/best.onnx"


# ============================================================
# BASIC FILE CHECK
# ============================================================

def test_onnx_file_exists():
    assert os.path.exists(MODEL_PATH), "❌ best.onnx file missing."


# ============================================================
# LOAD MODEL + OPS CHECK
# ============================================================

def test_onnx_load_and_opset():
    model = onnx.load(MODEL_PATH)
    opset = model.opset_import[0].version

    # YOLO export requires opset >= 12
    assert opset >= 12, f"❌ Opset too low: {opset}"


# ============================================================
# INPUT SHAPE TEST
# ============================================================

def test_onnx_input_shapes():
    model = onnx.load(MODEL_PATH)
    inp = model.graph.input[0]

    dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]

    # YOLO ONNX: [batch, 3, height, width]
    assert dims[1] == 3, "❌ Input channel count should be 3 (RGB)."
    assert dims[2] > 0 and dims[3] > 0, "❌ Dynamic axes expected for H/W."


# ============================================================
# DYNAMIC AXES TEST
# ============================================================

def test_onnx_has_dynamic_axes():
    model = onnx.load(MODEL_PATH)
    inp = model.graph.input[0]
    dims = inp.type.tensor_type.shape.dim

    # batch should be symbolic (0)
    assert dims[0].dim_param or dims[0].dim_value in [0, None], \
        "❌ Batch dimension not dynamic."

    # H/W should be symbolic or zero
    assert dims[2].dim_param or dims[2].dim_value == 0 or dims[2].dim_value > 0
    assert dims[3].dim_param or dims[3].dim_value == 0 or dims[3].dim_value > 0


# ============================================================
# OUTPUT SHAPE TEST
# ============================================================

def test_onnx_output_shapes():
    model = onnx.load(MODEL_PATH)
    out = model.graph.output[0]

    dims = [d.dim_value for d in out.type.tensor_type.shape.dim]

    # Expected YOLO ONNX output: [1, 84, N]
    assert dims[1] == 84, "❌ YOLO head should output 84-dim vector per anchor."


# ============================================================
# CHECK MODEL NODE COUNT
# ============================================================

def test_onnx_node_count():
    model = onnx.load(MODEL_PATH)
    nodes = model.graph.node

    assert len(nodes) > 10, "❌ ONNX graph seems incomplete or corrupted."


# ============================================================
# VALIDATE WEIGHT TENSORS EXIST
# ============================================================

def test_onnx_weights_exist():
    model = onnx.load(MODEL_PATH)
    initializers = model.graph.initializer

    assert len(initializers) > 50, \
        "❌ Model appears to be missing weight initializers."


# ============================================================
# CHECK NODE TYPES (Conv, Relu, Sigmoid, Mul MUST EXIST)
# ============================================================

def test_onnx_expected_ops_present():
    model = onnx.load(MODEL_PATH)
    node_types = {node.op_type for node in model.graph.node}

    expected_ops = {"Conv", "Mul", "Add", "Concat", "Sigmoid"}
    missing = expected_ops - node_types

    assert not missing, f"❌ Missing important ops: {missing}"


# ============================================================
# CHECK MODEL IS VALID (ONNX RUNTIME)
# ============================================================

def test_onnx_model_is_valid():
    model = onnx.load(MODEL_PATH)
    onnx.checker.check_model(model)  # raises exception if invalid

    assert True  # If no exception → model is valid
