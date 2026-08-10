# Quantization-Aware IoT Intrusion Detection

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.15](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)](https://tensorflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Lightweight anomaly detection for IoT networks using an Attention-enhanced CNN-LSTM with Quantization-Aware Training — achieving **>99% accuracy** with a **96 KB INT8 model** deployable on edge devices.

B.Tech project, IIT Bhubaneswar (May 2025) · Supervised by Dr. Sudipta Saha

---

## Overview

IoT devices generate massive volumes of network traffic but lack the compute resources to run full-scale deep learning models. This project addresses that gap by:

1. **Detecting intrusions** with an ACNN-LSTM hybrid that combines spatial feature extraction (CNN), temporal modeling (LSTM), and dynamic relevance weighting (attention)
2. **Compressing for edge deployment** via Quantization-Aware Training (QAT), reducing the model from 316 KB (FP32) to **96 KB (INT8)** — a **3.3x compression** with no accuracy loss
3. **Validating on two benchmarks** — N-BaIoT and IoT-23 — demonstrating cross-dataset generalization

## Key Results

| Dataset | Model | Accuracy | F1 | ROC-AUC | Model Size |
|---------|-------|----------|-----|---------|------------|
| N-BaIoT | FP32 | 99.90% | 99.90% | 1.0000 | 316 KB (TFLite) |
| N-BaIoT | **QAT INT8** | **99.91%** | **99.91%** | 0.9998 | **96 KB** |
| IoT-23 | FP32 | 99.94% | 100.0% | 0.9199 | 316 KB (TFLite) |
| IoT-23 | **QAT INT8** | **99.94%** | **99.97%** | 0.9497 | **96 KB** |

| Metric | FP32 TFLite | QAT INT8 TFLite | Improvement |
|--------|-------------|-----------------|-------------|
| Model size | ~316 KB | **96 KB** | **3.3x smaller** |
| Inference (IoT-23) | 0.391 ms | **0.193 ms** | **2.0x faster** |
| Parameters | 76,802 | 74,903 | 2.5% fewer |

## Architecture

```
Input (T, 1) ── PCA features as pseudo-sequences
  │
  ├─ Conv1D(64) → MaxPool → Dropout
  ├─ Conv1D(128) → MaxPool → Dropout
  ├─ LSTM(64, return_sequences)
  ├─ Attention: score → Softmax → weighted context
  ├─ BatchNorm → Dense(32) → Dropout
  └─ Sigmoid → Benign / Attack
```

Based on [Kolhar & Aldossary (2023)](https://doi.org/10.32604/cmc.2023.042726), extended with QAT for edge deployment.

<p align="center">
  <img src="docs/assets/nbaiot_fp32_visualkeras.png" alt="ACNN-LSTM architecture" width="700"/>
</p>

## Datasets

| Dataset | Samples | Features | Classes | Source |
|---------|---------|----------|---------|--------|
| [N-BaIoT](https://www.kaggle.com/datasets/avneets2103/type-data-nbaiot-processed) | 1,013,500 | 32 (PCA) | Benign / Attack | 9 IoT devices + botnets |
| [IoT-23](https://www.stratosphereips.org/datasets-iot23) | 973,034 | 20 (PCA + one-hot) | 2 attack types | 23 NetFlow scenarios |

See [docs/01-datasets.md](docs/01-datasets.md) for preprocessing details.

## Quantization-Aware Training

Standard post-training quantization degrades LSTM + attention models. QAT simulates INT8 arithmetic during training so the network learns quantization-robust weights:

- **Fake quantization** during forward pass, float32 gradients
- **Conv2D substitution** for Conv1D (tfmot compatibility)
- **TFLite INT8 export** with representative dataset calibration
- **SELECT_TF_OPS** enabled for LSTM support

<p align="center">
  <img src="docs/assets/slide_size_latency_comparison.png" alt="Quantization benefits" width="600"/>
</p>

Full details: [docs/03-quantization.md](docs/03-quantization.md)

## Quick Start

```bash
# Clone and install
git clone https://github.com/strike0702/quantization-aware-iot-intrusion-detection.git && cd quantization-aware-iot-intrusion-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

# Place datasets in data/nbaiot/ and data/iot23/ (see docs/01-datasets.md)

# Train FP32 baseline
python -m iot_ids.train --dataset nbaiot --mode fp32

# Train QAT model
python -m iot_ids.train --dataset nbaiot --mode qat

# Evaluate
python -m iot_ids.evaluate --dataset nbaiot --mode fp32
python -m iot_ids.evaluate --dataset nbaiot --mode qat

# Convert to TFLite and benchmark
python -m iot_ids.quantize  --dataset nbaiot --mode qat
python -m iot_ids.benchmark --dataset nbaiot --mode qat
```

See [docs/05-reproducing.md](docs/05-reproducing.md) for the full pipeline.

## Project Structure

```
├── src/iot_ids/           # Installable Python package
│   ├── config.py          # Dataclass configs
│   ├── data.py            # N-BaIoT & IoT-23 loaders
│   ├── models.py          # FP32 & QAT model builders
│   ├── train.py           # Training CLI
│   ├── evaluate.py        # Evaluation CLI (ROC-AUC, PR-AUC, confusion matrix)
│   ├── quantize.py        # TFLite FP32 + INT8 conversion
│   └── benchmark.py       # Size & latency benchmarking
├── notebooks/             # Original Colab notebooks (with outputs)
├── docs/                  # Documentation + extracted figures
├── results/               # Metrics JSON (transcribed from experiments)
├── reports/               # BTP thesis PDF + defense slides
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

## Documentation

| Document | Description |
|----------|-------------|
| [Datasets](docs/01-datasets.md) | N-BaIoT & IoT-23 preprocessing |
| [Architecture](docs/02-architecture.md) | ACNN-LSTM design & hyperparameters |
| [Quantization](docs/03-quantization.md) | QAT workflow & TFLite deployment |
| [Results](docs/04-results.md) | Full metrics tables & comparisons |
| [Reproducing](docs/05-reproducing.md) | Step-by-step reproduction guide |

## Future Work

- **Edge hardware benchmarks** — Raspberry Pi / ESP32 via TFLite Micro with RAM and energy profiling
- **Compression ablation** — FP32 vs FP16 vs PTQ-INT8 vs QAT-INT8 vs pruning on one Pareto plot
- **Architecture ablation** — CNN-only, LSTM-only, CNN-LSTM, ACNN-LSTM to validate attention contribution
- **Multi-class evaluation** — Per-attack precision/recall on IoT-23's full label set
- **Cross-dataset transfer** — Train on N-BaIoT, test on IoT-23 for zero-day robustness
- **Multi-seed experiments** — Mean ± std over 5 seeds for statistical rigor

## Citation

If you use this work, please cite:

```bibtex
@thesis{bagchi2025iotids,
  author  = {Shreyan Bagchi},
  title   = {IoT Device Anomaly Detection with Quantization-Aware ACNN-LSTM},
  school  = {Indian Institute of Technology Bhubaneswar},
  year    = {2025},
  type    = {B.Tech Project Report},
  advisor = {Dr. Sudipta Saha}
}
```

### Related work

> Kolhar, M. & Aldossary, S. M. (2023). DL-Powered Anomaly Identification System for Enhanced IoT Data Security. *Computers, Materials & Continua*, 77(3), 2857–2879. [doi:10.32604/cmc.2023.042726](https://doi.org/10.32604/cmc.2023.042726)

## License

This project is licensed under the [MIT License](LICENSE).

## Acknowledgements

- Dr. Sudipta Saha, IIT Bhubaneswar — project advisor
- Kolhar & Aldossary (2023) — ACNN-LSTM architecture basis
- Stratosphere IPS — IoT-23 dataset
- TensorFlow Model Optimization team — QAT toolkit
