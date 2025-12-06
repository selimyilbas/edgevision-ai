#!/usr/bin/env python3
"""
build_trt_engine.py

PyTorch -> ONNX (ayrı scriptte) -> TensorRT engine oluşturma scripti.

Özellikler:
- ONNX'ten TensorRT network parse
- Dynamic axes için optimization profile (images inputu için)
- FP16 ve INT8 (calibration cache ile) desteği
- Workspace size ayarı
- Batch size ve min/opt/max çözünürlük parametreleri
"""

import argparse
import os
import sys

import tensorrt as trt  # NVIDIA TensorRT Python API

TRT_LOGGER = trt.Logger(trt.Logger.INFO)


class EntropyCalibratorFromCache(trt.IInt8EntropyCalibrator2):
    """
    INT8 calibration cache kullanarak engine oluşturmak için dummy calibrator.
    Bu sınıf, calibrate_int8.py tarafından oluşturulan calibration.cache dosyasını
    okur ve TensorRT builder'a geri verir.
    """

    def __init__(self, cache_file: str):
        super().__init__()
        self.cache_file = cache_file
        self._cache = None

        if not os.path.isfile(self.cache_file):
            raise FileNotFoundError(f"INT8 calibration cache not found: {self.cache_file}")

        with open(self.cache_file, "rb") as f:
            self._cache = f.read()
        TRT_LOGGER.log(trt.Logger.INFO, f"Loaded INT8 calibration cache from {self.cache_file}")

    def get_batch_size(self) -> int:
        # Cache bazlı calibrator olduğu için burada gerçek batch kullanılmıyor.
        return 1

    def get_batch(self, names):
        # Cache bazlı kullanımda gerçek batch verisi gerekmiyor.
        return None

    def read_calibration_cache(self):
        return self._cache

    def write_calibration_cache(self, cache):
        # Burada yeni cache yazılmayacak; sadece mevcut cache kullanılıyor.
        return
        

def build_engine(
    onnx_path: str,
    engine_path: str,
    fp16: bool = False,
    int8: bool = False,
    calib_cache: str | None = None,
    max_workspace_size_mb: int = 4096,
    min_shape=(1, 3, 480, 640),
    opt_shape=(4, 3, 640, 640),
    max_shape=(8, 3, 960, 960),
    input_name: str = "images",
):
    """ONNX dosyasından TensorRT engine oluşturur."""
    if not os.path.isfile(onnx_path):
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    if int8 and calib_cache is None:
        raise ValueError("INT8 modunda calib_cache parametresi zorunludur.")

    TRT_LOGGER.log(trt.Logger.INFO, f"Loading ONNX model from: {onnx_path}")

    with trt.Builder(TRT_LOGGER) as builder, \
         builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) as network, \
         trt.OnnxParser(network, TRT_LOGGER) as parser, \
         builder.create_builder_config() as config:

        # Workspace
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, max_workspace_size_mb * 1024 * 1024)
        TRT_LOGGER.log(trt.Logger.INFO, f"Max workspace size: {max_workspace_size_mb} MB")

        # ONNX parse
        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                TRT_LOGGER.log(trt.Logger.ERROR, "Failed to parse ONNX model.")
                for i in range(parser.num_errors):
                    TRT_LOGGER.log(trt.Logger.ERROR, str(parser.get_error(i)))
                raise RuntimeError("ONNX parsing failed.")

        # Optimization profile (dynamic shape)
        profile = builder.create_optimization_profile()
        # shapes: (N, C, H, W)
        profile.set_shape(input_name, min_shape, opt_shape, max_shape)
        config.add_optimization_profile(profile)

        # Precision flags
        if fp16:
            if builder.platform_has_fast_fp16:
                TRT_LOGGER.log(trt.Logger.INFO, "Enabling FP16 mode.")
                config.set_flag(trt.BuilderFlag.FP16)
            else:
                TRT_LOGGER.log(trt.Logger.WARNING, "Platform does not support fast FP16. Continuing in FP32.")

        if int8:
            if not builder.platform_has_fast_int8:
                TRT_LOGGER.log(trt.Logger.WARNING, "Platform does not support fast INT8. Continuing anyway.")
            TRT_LOGGER.log(trt.Logger.INFO, "Enabling INT8 mode with calibration cache.")
            config.set_flag(trt.BuilderFlag.INT8)
            config.int8_calibrator = EntropyCalibratorFromCache(calib_cache)

        # Max batch (explicit batch olsa da bazı sürümlerde gerekli olabiliyor)
        builder.max_batch_size = max_shape[0]

        TRT_LOGGER.log(trt.Logger.INFO, "Building TensorRT engine. This may take a while...")
        engine = builder.build_engine(network, config)

        if engine is None:
            raise RuntimeError("Failed to build TensorRT engine.")

        os.makedirs(os.path.dirname(engine_path), exist_ok=True)
        with open(engine_path, "wb") as f:
            f.write(engine.serialize())

        TRT_LOGGER.log(trt.Logger.INFO, f"Saved TensorRT engine to: {engine_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Build TensorRT engine from ONNX model.")
    parser.add_argument("--onnx", type=str, required=True, help="Path to ONNX model.")
    parser.add_argument("--engine", type=str, required=True, help="Output path for .engine file.")

    # Precision
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 precision.")
    parser.add_argument("--int8", action="store_true", help="Enable INT8 precision (requires calibration cache).")
    parser.add_argument("--calib-cache", type=str, default=None, help="Path to INT8 calibration cache file.")

    # Workspace and shapes
    parser.add_argument("--max-workspace-mb", type=int, default=4096, help="Max workspace size in MB.")
    parser.add_argument(
        "--min-shape",
        nargs=4,
        type=int,
        default=[1, 3, 480, 640],
        metavar=("N", "C", "H", "W"),
        help="Minimum optimization profile shape.",
    )
    parser.add_argument(
        "--opt-shape",
        nargs=4,
        type=int,
        default=[4, 3, 640, 640],
        metavar=("N", "C", "H", "W"),
        help="Optimal optimization profile shape.",
    )
    parser.add_argument(
        "--max-shape",
        nargs=4,
        type=int,
        default=[8, 3, 960, 960],
        metavar=("N", "C", "H", "W"),
        help="Maximum optimization profile shape.",
    )
    parser.add_argument("--input-name", type=str, default="images", help="Input tensor name in ONNX graph.")
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.fp16 and not args.int8:
        print("⚠️  Neither --fp16 nor --int8 specified. Defaulting to FP16.")
        args.fp16 = True

    if args.int8 and args.calib_cache is None:
        print("❌ INT8 mode requires --calib-cache.")
        sys.exit(1)

    build_engine(
        onnx_path=args.onnx,
        engine_path=args.engine,
        fp16=args.fp16,
        int8=args.int8,
        calib_cache=args.calib_cache,
        max_workspace_size_mb=args.max_workspace_mb,
        min_shape=tuple(args.min_shape),
        opt_shape=tuple(args.opt_shape),
        max_shape=tuple(args.max_shape),
        input_name=args.input_name,
    )


if __name__ == "__main__":
    main()
