"""TFLite model size and inference latency benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from iot_ids.config import BenchmarkConfig, DataConfig, RunConfig
from iot_ids.data import ensure_data_layout, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark TFLite model size and latency")
    parser.add_argument("--dataset", choices=["nbaiot", "iot23"], default="nbaiot")
    parser.add_argument("--mode", choices=["fp32", "qat"], default="fp32")
    parser.add_argument("--tflite-fp32", type=Path, default=None)
    parser.add_argument("--tflite-int8", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--num-runs", type=int, default=100)
    parser.add_argument("--warmup-runs", type=int, default=10)
    return parser.parse_args()


def get_model_size_kb(path: Path) -> float:
    return path.stat().st_size / 1024


def benchmark_interpreter(
    interpreter: tf.lite.Interpreter,
    sample: np.ndarray,
    num_runs: int,
    warmup_runs: int,
    is_int8: bool = False,
) -> float:
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_index = input_details[0]["index"]

    if is_int8:
        scale, zero_point = input_details[0]["quantization"]
        if scale <= 0:
            raise ValueError("Invalid INT8 quantization scale (<= 0)")
        sample_input = (sample / scale + zero_point).astype(np.int8)
    else:
        sample_input = sample.astype(np.float32)

    for _ in range(warmup_runs):
        interpreter.set_tensor(input_index, sample_input)
        interpreter.invoke()

    times_ms = []
    for _ in range(num_runs):
        interpreter.set_tensor(input_index, sample_input)
        start = time.perf_counter()
        interpreter.invoke()
        end = time.perf_counter()
        times_ms.append((end - start) * 1000)

    return float(np.mean(times_ms))


def main() -> None:
    args = parse_args()

    data_cfg = DataConfig(dataset=args.dataset, data_dir=args.data_dir)
    bcfg = BenchmarkConfig(num_runs=args.num_runs, warmup_runs=args.warmup_runs)
    run_cfg = RunConfig(dataset=args.dataset, mode=args.mode, results_dir=args.results_dir)

    fp32_path = args.tflite_fp32 or run_cfg.tflite_fp32_path
    int8_path = args.tflite_int8 or run_cfg.tflite_int8_path

    try:
        splits = load_dataset(data_cfg)
    except FileNotFoundError:
        print(f"Data not found under {args.data_dir}/")
        ensure_data_layout(args.data_dir)
        sys.exit(1)

    sample = splits.x_test[0:1]
    results: dict = {"dataset": args.dataset, "mode": args.mode}

    if fp32_path.exists():
        interp_fp32 = tf.lite.Interpreter(model_path=str(fp32_path))
        interp_fp32.allocate_tensors()
        fp32_latency = benchmark_interpreter(
            interp_fp32, sample, bcfg.num_runs, bcfg.warmup_runs, is_int8=False
        )
        results["fp32_tflite"] = {
            "path": str(fp32_path),
            "size_kb": round(get_model_size_kb(fp32_path), 2),
            "latency_ms": round(fp32_latency, 3),
        }
        print(f"FP32 TFLite:  {results['fp32_tflite']['size_kb']:.2f} KB  |  {fp32_latency:.3f} ms/sample")
    else:
        print(f"FP32 TFLite not found: {fp32_path}")

    if int8_path.exists():
        interp_int8 = tf.lite.Interpreter(model_path=str(int8_path))
        interp_int8.allocate_tensors()
        try:
            int8_latency = benchmark_interpreter(
                interp_int8, sample, bcfg.num_runs, bcfg.warmup_runs, is_int8=True
            )
            results["int8_tflite"] = {
                "path": str(int8_path),
                "size_kb": round(get_model_size_kb(int8_path), 2),
                "latency_ms": round(int8_latency, 3),
            }
            print(f"INT8 TFLite:  {results['int8_tflite']['size_kb']:.2f} KB  |  {int8_latency:.3f} ms/sample")

            if "fp32_tflite" in results:
                ratio = results["fp32_tflite"]["size_kb"] / results["int8_tflite"]["size_kb"]
                speedup = results["fp32_tflite"]["latency_ms"] / results["int8_tflite"]["latency_ms"]
                results["compression_ratio"] = round(ratio, 2)
                results["speedup_ratio"] = round(speedup, 2)
                print(f"Compression: {ratio:.1f}x  |  Speedup: {speedup:.1f}x")
        except ValueError as exc:
            print(f"INT8 benchmark skipped: {exc}")
    else:
        print(f"INT8 TFLite not found: {int8_path}")

    results["benchmark_config"] = {
        "num_runs": bcfg.num_runs,
        "warmup_runs": bcfg.warmup_runs,
        "note": "Latency measured on local CPU via TFLite interpreter; hardware-dependent.",
    }

    out_path = args.results_dir / f"{args.dataset}_{args.mode}_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
