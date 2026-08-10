"""Evaluation CLI with classification metrics and confusion matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from iot_ids.config import DataConfig, RunConfig
from iot_ids.data import ensure_data_layout, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ACNN-LSTM intrusion detection model")
    parser.add_argument("--dataset", choices=["nbaiot", "iot23"], default="nbaiot")
    parser.add_argument("--mode", choices=["fp32", "qat"], default="fp32")
    parser.add_argument("--model-path", type=Path, default=None, help="Path to .h5 or SavedModel")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold")
    return parser.parse_args()


def load_trained_model(model_path: Path, mode: str) -> tf.keras.Model:
    if mode == "qat" and model_path.is_dir():
        with tfmot.quantization.keras.quantize_scope():
            return tf.keras.models.load_model(str(model_path))
    return tf.keras.models.load_model(str(model_path))


def evaluate_model(
    model: tf.keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    preds = model.predict(x_test, verbose=0).ravel()
    pred_labels = (preds >= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(y_test, pred_labels)),
        "precision": float(precision_score(y_test, pred_labels, zero_division=0)),
        "recall": float(recall_score(y_test, pred_labels, zero_division=0)),
        "f1": float(f1_score(y_test, pred_labels, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, preds)),
        "pr_auc": float(average_precision_score(y_test, preds)),
        "confusion_matrix": confusion_matrix(y_test, pred_labels).tolist(),
        "threshold": threshold,
        "num_samples": int(len(y_test)),
    }


def main() -> None:
    args = parse_args()

    data_cfg = DataConfig(dataset=args.dataset, data_dir=args.data_dir)
    run_cfg = RunConfig(dataset=args.dataset, mode=args.mode, results_dir=args.results_dir)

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

    model = load_trained_model(model_path, args.mode)
    metrics = evaluate_model(model, splits.x_test, splits.y_test, args.threshold)
    metrics["dataset"] = args.dataset
    metrics["mode"] = args.mode
    metrics["model_path"] = str(model_path)

    out_path = args.results_dir / f"{args.dataset}_{args.mode}_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{args.dataset.upper()} {args.mode.upper()} Test Results:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1']:.4f}")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
    print(f"  Confusion matrix: {metrics['confusion_matrix']}")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
