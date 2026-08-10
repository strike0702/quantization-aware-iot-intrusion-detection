"""Configuration dataclasses for training, evaluation, and quantization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


DatasetName = Literal["nbaiot", "iot23"]
ModelMode = Literal["fp32", "qat"]


@dataclass
class DataConfig:
    """Paths and preprocessing settings for a dataset."""

    dataset: DatasetName = "nbaiot"
    data_dir: Path = field(default_factory=lambda: Path("data"))

    # N-BaIoT: preprocessed CSV splits with 32 PCA components
    nbaiot_train_x: str = "TrainDx.csv"
    nbaiot_train_y: str = "TrainDy.csv"
    nbaiot_val_x: str = "ValDx.csv"
    nbaiot_val_y: str = "ValDy.csv"
    nbaiot_test_x: str = "TestDx.csv"
    nbaiot_test_y: str = "TestDy.csv"
    nbaiot_seq_len: int = 32

    # IoT-23: single processed CSV, PCA + one-hot encoding
    iot23_csv: str = "IoT23_processed.csv"
    iot23_classes: tuple[str, ...] = ("PartOfAHorizontalPortScan", "C&C-HeartBeat")
    iot23_pca_variance: float = 0.95
    iot23_test_size: float = 0.2
    iot23_val_size: float = 0.2
    iot23_seq_len: int = 20

    random_state: int = 42

    @property
    def seq_len(self) -> int:
        return self.nbaiot_seq_len if self.dataset == "nbaiot" else self.iot23_seq_len


@dataclass
class ModelConfig:
    """Hyperparameters for ACNN-LSTM architecture and training."""

    conv_filters: tuple[int, int] = (64, 128)
    conv_kernel_size: int = 3
    lstm_units: int = 64
    dense_units: int = 32
    dropout_cnn: float = 0.3
    dropout_dense: float = 0.5
    l2_reg: float = 0.001

    optimizer: str = "adam"
    learning_rate: float = 0.001
    batch_size: int = 512
    epochs: int = 5
    early_stopping_patience: int = 3
    reduce_lr_patience: int = 5
    reduce_lr_factor: float = 0.2
    min_lr: float = 0.0001


@dataclass
class QuantizeConfig:
    """Settings for TFLite conversion and INT8 calibration."""

    representative_samples: int = 100
    inference_input_type: str = "int8"
    inference_output_type: str = "int8"
    use_select_tf_ops: bool = True
    lower_tensor_list_ops: bool = False


@dataclass
class BenchmarkConfig:
    """Settings for latency and size benchmarking."""

    num_runs: int = 100
    warmup_runs: int = 10


@dataclass
class RunConfig:
    """Top-level run configuration."""

    dataset: DatasetName = "nbaiot"
    mode: ModelMode = "fp32"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    quantize: QuantizeConfig = field(default_factory=QuantizeConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    output_dir: Path = field(default_factory=lambda: Path("models"))
    results_dir: Path = field(default_factory=lambda: Path("results"))

    def __post_init__(self) -> None:
        self.data.dataset = self.dataset
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    @property
    def model_path(self) -> Path:
        return self.output_dir / f"{self.dataset}_{self.mode}_model.h5"

    @property
    def savedmodel_path(self) -> Path:
        return self.output_dir / f"{self.dataset}_{self.mode}_savedmodel"

    @property
    def tflite_fp32_path(self) -> Path:
        return self.output_dir / f"{self.dataset}_{self.mode}_fp32.tflite"

    @property
    def tflite_int8_path(self) -> Path:
        return self.output_dir / f"{self.dataset}_{self.mode}_int8.tflite"
