"""TFLite conversion CLI for FP32 and full INT8 quantized models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot

from iot_ids.config import DataConfig, QuantizeConfig, RunConfig
from iot_ids.data import ensure_data_layout, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Keras model to TFLite (FP32 and INT8)")
    parser.add_argument("--dataset", choices=["nbaiot", "iot23"], default="nbaiot")
    parser.add_argument("--mode", choices=["fp32", "qat"], default="fp32")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--representative-samples",
        type=int,
        default=100,
        help="Number of calibration samples for INT8 conversion",
    )
    return parser.parse_args()


def convert_fp32(model: tf.keras.Model, output_path: Path, qcfg: QuantizeConfig) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if qcfg.use_select_tf_ops:
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS,
        ]
    converter._experimental_lower_tensor_list_ops = qcfg.lower_tensor_list_ops
    tflite_model = converter.convert()
    output_path.write_bytes(tflite_model)
    print(f"FP32 TFLite saved to {output_path} ({len(tflite_model) / 1024:.2f} KB)")


def convert_int8(
    savedmodel_path: Path,
    output_path: Path,
    x_train: np.ndarray,
    qcfg: QuantizeConfig,
) -> None:
    converter = tf.lite.TFLiteConverter.from_saved_model(str(savedmodel_path))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    if qcfg.use_select_tf_ops:
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS,
        ]
    converter._experimental_lower_tensor_list_ops = qcfg.lower_tensor_list_ops
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    def representative_data_gen():
        n = min(qcfg.representative_samples, len(x_train))
        for i in range(n):
            yield [x_train[i : i + 1].astype(np.float32)]

    converter.representative_dataset = representative_data_gen
    tflite_model = converter.convert()
    output_path.write_bytes(tflite_model)
    print(f"INT8 TFLite saved to {output_path} ({len(tflite_model) / 1024:.2f} KB)")


def main() -> None:
    args = parse_args()

    data_cfg = DataConfig(dataset=args.dataset, data_dir=args.data_dir)
    qcfg = QuantizeConfig(representative_samples=args.representative_samples)
    run_cfg = RunConfig(
        dataset=args.dataset,
        mode=args.mode,
        data=data_cfg,
        quantize=qcfg,
        output_dir=args.output_dir,
    )

    model_path = args.model_path or (
        run_cfg.savedmodel_path if args.mode == "qat" else run_cfg.model_path
    )

    if not model_path.exists():
        print(f"Model not found: {model_path}")
        sys.exit(1)

    try:
        splits = load_dataset(data_cfg)
    except FileNotFoundError:
        print(f"Data not found under {args.data_dir}/")
        ensure_data_layout(args.data_dir)
        sys.exit(1)

    if args.mode == "qat":
        with tfmot.quantization.keras.quantize_scope():
            model = tf.keras.models.load_model(str(model_path))
        convert_fp32(model, run_cfg.tflite_fp32_path, qcfg)
        convert_int8(model_path, run_cfg.tflite_int8_path, splits.x_train, qcfg)
    else:
        model = tf.keras.models.load_model(str(model_path))
        convert_fp32(model, run_cfg.tflite_fp32_path, qcfg)


if __name__ == "__main__":
    main()
