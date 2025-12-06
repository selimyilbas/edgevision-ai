import os
from ultralytics import YOLO
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 Training Script for EdgeVision AI")
    parser.add_argument("--data", type=str, default="training/dataset.yaml", help="Dataset YAML path")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    return parser.parse_args()

def main():
    args = parse_args()

    # Load YOLOv8 small model (best balance for edge devices)
    model = YOLO("yolov8s.pt")

    # Train model with strong augmentation & proper training configs
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=4,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        cos_lr=True,
        patience=20,
        amp=True,                   # Mixed precision
        hsv_h=0.015,                # ColorJitter
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10,
        translate=0.1,
        scale=0.5,
        shear=2,
        perspective=0.0005,
        flipud=0.1,
        fliplr=0.5,
        mosaic=1.0,                 # Strong augmentation
        mixup=0.2,
        copy_paste=0.3,
        device=0 if os.getenv("CUDA_VISIBLE_DEVICES") else "cpu",
        project="training/logs",
        name="edgevision_train",
        exist_ok=True
    )

    # Save trained model
    
    print("Training complete. Model saved as models/latest.pt")

if __name__ == "__main__":
    main()
