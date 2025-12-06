import argparse
from ultralytics import YOLO
import os
import sys


def export_to_onnx(model_path: str, output_dir: str, opset: int = 12):
    """
    Exports a YOLO model (.pt) to ONNX format.

    Args:
        model_path (str): Path to the YOLO .pt model file.
        output_dir (str): Directory to save the ONNX file.
        opset (int): ONNX opset version (default: 12).
    """

    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    print(f"🚀 Loading model from: {model_path}")
    model = YOLO(model_path)

    print(f"🔄 Exporting to ONNX (opset={opset})...")
    model.export(format="onnx", opset=opset)

    onnx_path = os.path.join(output_dir, "best.onnx")

    if os.path.exists(onnx_path):
        print(f"✅ Export complete: {onnx_path}")
    else:
        print("⚠️ ONNX export finished but file not detected. Check Ultralytics logs.")


def parse_args():
    parser = argparse.ArgumentParser(description="Export YOLO model to ONNX format")

    parser.add_argument(
        "--model-path",
        type=str,
        default="models/best.pt",
        help="Path to trained YOLO .pt file"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Directory to save ONNX output"
    )

    parser.add_argument(
        "--opset",
        type=int,
        default=12,
        help="ONNX opset version"
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_to_onnx(args.model_path, args.output_dir, args.opset)

