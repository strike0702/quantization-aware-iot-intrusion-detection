"""Training CLI for FP32 and QAT ACNN-LSTM models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tqdm.keras import TqdmCallback

from iot_ids.config import DataConfig, ModelConfig, RunConfig
from iot_ids.data import ensure_data_layout, load_dataset
from iot_ids.models import build_acnn_lstm, build_qat_acnn_lstm, compile_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ACNN-LSTM intrusion detection model")
    parser.add_argument(
        "--dataset",
        choices=["nbaiot", "iot23"],
        default="nbaiot",
        help="Dataset to train on",
    )
    parser.add_argument(
        "--mode",
        choices=["fp32", "qat"],
        default="fp32",
        help="Training mode: full-precision or quantization-aware",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Root data directory")
    parser.add_argument("--output-dir", type=Path, default=Path("models"), help="Model output directory")
    parser.add_argument("--epochs", type=int, default=5, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=512, help="Training batch size")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Adam learning rate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_cfg = DataConfig(dataset=args.dataset, data_dir=args.data_dir)
    model_cfg = ModelConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    run_cfg = RunConfig(
        dataset=args.dataset,
        mode=args.mode,
        data=data_cfg,
        model=model_cfg,
        output_dir=args.output_dir,
    )

    try:
        splits = load_dataset(data_cfg)
    except FileNotFoundError:
        print(f"Data not found under {args.data_dir}/")
        ensure_data_layout(args.data_dir)
        sys.exit(1)

    print(f"Dataset: {args.dataset}  |  Mode: {args.mode}")
    print(f"Train: {splits.x_train.shape}  Val: {splits.x_val.shape}  Test: {splits.x_test.shape}")

    input_shape = (splits.seq_len, 1)
    if args.mode == "fp32":
        model = build_acnn_lstm(input_shape, model_cfg)
    else:
        model = build_qat_acnn_lstm(input_shape, model_cfg)

    compile_model(model, model_cfg)
    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=model_cfg.early_stopping_patience,
            restore_best_weights=True,
        ),
        TqdmCallback(verbose=1),
    ]
    if args.mode == "fp32":
        callbacks.insert(
            1,
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=model_cfg.reduce_lr_factor,
                patience=model_cfg.reduce_lr_patience,
                min_lr=model_cfg.min_lr,
            ),
        )

    model.fit(
        splits.x_train,
        splits.y_train,
        epochs=model_cfg.epochs,
        batch_size=model_cfg.batch_size,
        validation_data=(splits.x_val, splits.y_val),
        callbacks=callbacks,
        verbose=0,
    )

    if args.mode == "qat":
        run_cfg.savedmodel_path.mkdir(parents=True, exist_ok=True)
        model.save(str(run_cfg.savedmodel_path))
        print(f"Saved QAT SavedModel to {run_cfg.savedmodel_path}")
    else:
        model.save(str(run_cfg.model_path))
        print(f"Saved FP32 model to {run_cfg.model_path}")


if __name__ == "__main__":
    main()
