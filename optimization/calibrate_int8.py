#!/usr/bin/env python3
"""
calibrate_int8.py

Entropy-based INT8 calibration for TensorRT.
Loads a calibration dataset folder, preprocesses images, and generates calibration.cache.

"""

import os
import cv2
import numpy as np
import argparse
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.INFO)


class ImageEntropyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, image_dir, batch_size, input_shape, cache_file="calibration.cache"):
        super().__init__()

        self.image_paths = [
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in {image_dir}")

        self.batch_size = batch_size
        self.cache_file = cache_file
        self.input_shape = input_shape  # (C, H, W)

        self.current_index = 0

        # allocate memory
        self.device_input = trt.cuda_malloc(self.batch_size * np.prod(self.input_shape) * np.float32().itemsize)

        TRT_LOGGER.log(trt.Logger.INFO, f"Loaded {len(self.image_paths)} images for INT8 calibration.")

    def preprocess(self, img_path):
        img = cv2.imread(img_path)
        img = cv2.resize(img, (self.input_shape[2], self.input_shape[1]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # CHW
        return img

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.current_index >= len(self.image_paths):
            return None

        batch_paths = self.image_paths[self.current_index : self.current_index + self.batch_size]
        batch_data = np.zeros((self.batch_size, *self.input_shape), dtype=np.float32)

        for i, img_path in enumerate(batch_paths):
            batch_data[i] = self.preprocess(img_path)

        # Copy to device
        trt.memcpy_htod(self.device_input, batch_data)

        self.current_index += self.batch_size
        return [int(self.device_input)]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            TRT_LOGGER.log(trt.Logger.INFO, f"Using existing calibration cache: {self.cache_file}")
            with open(self.cache_file, "rb") as f:
                return f.read()

        return None

    def write_calibration_cache(self, cache):
        TRT_LOGGER.log(trt.Logger.INFO, f"Saving calibration cache to {self.cache_file}")
        with open(self.cache_file, "wb") as f:
            f.write(cache)


def parse_args():
    parser = argparse.ArgumentParser(description="INT8 Calibration for TensorRT")
    parser.add_argument("--data", type=str, required=True, help="Path to calibration image folder.")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--cache", type=str, default="models/calibration.cache")
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--width", type=int, default=640)
    return parser.parse_args()


def main():
    args = parse_args()

    input_shape = (3, args.height, args.width)

    calibrator = ImageEntropyCalibrator(
        image_dir=args.data,
        batch_size=args.batch,
        input_shape=input_shape,
        cache_file=args.cache,
    )

    TRT_LOGGER.log(trt.Logger.INFO, "Calibration setup done. Run `build_trt_engine.py --int8 --calib-cache` to generate INT8 engine.")


if __name__ == "__main__":
    main()
