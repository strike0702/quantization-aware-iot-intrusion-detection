"""Data loading and preprocessing for N-BaIoT and IoT-23 datasets."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle

from iot_ids.config import DataConfig


class DatasetSplits(NamedTuple):
    """Train / validation / test arrays shaped for Conv1D input."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    seq_len: int


def _binary_labels(raw: np.ndarray) -> np.ndarray:
    """Map string labels: '0' or benign -> 0, everything else -> 1."""
    return np.where(raw.astype(str) == "0", 0, 1).astype(np.int32)


def _reshape_for_conv1d(x: np.ndarray, seq_len: int) -> np.ndarray:
    """Reshape flat feature vectors to (samples, timesteps, channels)."""
    return x.reshape((-1, seq_len, 1)).astype(np.float32)


def load_nbaiot(config: DataConfig) -> DatasetSplits:
    """
    Load preprocessed N-BaIoT CSV splits.

    Expects six files under ``config.data_dir / nbaiot`` with 32 PCA components
    per sample and binary labels (0 = benign, 1 = attack).
    """
    root = config.data_dir / "nbaiot"

    x_train = pd.read_csv(root / config.nbaiot_train_x, header=None).astype(np.float32).values
    y_train = _binary_labels(
        pd.read_csv(root / config.nbaiot_train_y, header=None).values.ravel()
    )
    x_val = pd.read_csv(root / config.nbaiot_val_x, header=None).astype(np.float32).values
    y_val = _binary_labels(
        pd.read_csv(root / config.nbaiot_val_y, header=None).values.ravel()
    )
    x_test = pd.read_csv(root / config.nbaiot_test_x, header=None).astype(np.float32).values
    y_test = _binary_labels(
        pd.read_csv(root / config.nbaiot_test_y, header=None).values.ravel()
    )

    seq_len = config.nbaiot_seq_len
    x_train = _reshape_for_conv1d(x_train, seq_len)
    x_val = _reshape_for_conv1d(x_val, seq_len)
    x_test = _reshape_for_conv1d(x_test, seq_len)

    x_train, y_train = shuffle(x_train, y_train, random_state=config.random_state)

    return DatasetSplits(x_train, y_train, x_val, y_val, x_test, y_test, seq_len)


def load_iot23(config: DataConfig) -> DatasetSplits:
    """
    Load IoT-23 processed CSV, apply StandardScaler + PCA, and split.

    Filters to two attack classes (matching the notebook experiment), maps them
    to binary labels, and produces 20-dimensional feature vectors (4 PCA +
    16 one-hot categorical columns).
    """
    csv_path = config.data_dir / "iot23" / config.iot23_csv
    df = pd.read_csv(csv_path)
    df = df.dropna()

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    df = df[df["label"].isin(config.iot23_classes)]
    df["label"] = df["label"].apply(
        lambda x: 0 if x == config.iot23_classes[0] else 1
    )

    x = df.drop("label", axis=1)
    y = df["label"].values.astype(np.int32)

    num_cols = [
        "duration",
        "orig_bytes",
        "resp_bytes",
        "missed_bytes",
        "orig_pkts",
        "orig_ip_bytes",
        "resp_pkts",
        "resp_ip_bytes",
    ]
    categorical_cols = [col for col in x.columns if col not in num_cols]

    scaler = StandardScaler()
    x_scaled = x.copy()
    x_scaled[num_cols] = scaler.fit_transform(x[num_cols])

    pca = PCA(n_components=config.iot23_pca_variance)
    x_numeric = pca.fit_transform(x_scaled[num_cols])
    n_components = x_numeric.shape[1]

    x_pca = pd.DataFrame(
        x_numeric,
        columns=[f"pca_{i + 1}" for i in range(n_components)],
    )
    if categorical_cols:
        x_pca = pd.concat(
            [x_pca, x_scaled[categorical_cols].reset_index(drop=True)],
            axis=1,
        )

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x_pca,
        y,
        test_size=config.iot23_test_size,
        stratify=y,
        random_state=config.random_state,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=config.iot23_val_size,
        stratify=y_train_val,
        random_state=config.random_state,
    )

    seq_len = x_train.shape[1]
    x_train = _reshape_for_conv1d(x_train.values, seq_len)
    x_val = _reshape_for_conv1d(x_val.values, seq_len)
    x_test = _reshape_for_conv1d(x_test.values, seq_len)

    x_train, y_train = shuffle(x_train, y_train, random_state=config.random_state)

    return DatasetSplits(x_train, y_train, x_val, y_val, x_test, y_test, seq_len)


def load_dataset(config: DataConfig) -> DatasetSplits:
    """Dispatch to the appropriate loader based on ``config.dataset``."""
    if config.dataset == "nbaiot":
        return load_nbaiot(config)
    if config.dataset == "iot23":
        return load_iot23(config)
    raise ValueError(f"Unknown dataset: {config.dataset}")


def ensure_data_layout(data_dir: Path) -> None:
    """Print expected directory layout when data is missing."""
    layout = """
Expected data layout:

  data/nbaiot/
    TrainDx.csv, TrainDy.csv
    ValDx.csv,   ValDy.csv
    TestDx.csv,  TestDy.csv

  data/iot23/
    IoT23_processed.csv

Download links:
  - N-BaIoT: https://www.kaggle.com/datasets/avneets2103/type-data-nbaiot-processed
  - IoT-23:  https://www.stratosphereips.org/datasets-iot23
"""
    print(layout)
