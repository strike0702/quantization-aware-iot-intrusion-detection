# Reproducing Results

This guide walks through training, evaluating, quantizing, and benchmarking the ACNN-LSTM models from scratch.

## Prerequisites

- Python 3.9+
- 8+ GB RAM (datasets are large)
- GPU recommended for training (CPU works but is slower)

## Setup

```bash
git clone https://github.com/strike0702/quantization-aware-iot-intrusion-detection.git
cd quantization-aware-iot-intrusion-detection

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

## Prepare data

Download datasets and place them in the expected layout (see [01-datasets.md](01-datasets.md)):

```
data/
  nbaiot/
    TrainDx.csv  TrainDy.csv
    ValDx.csv    ValDy.csv
    TestDx.csv   TestDy.csv
  iot23/
    IoT23_processed.csv
```

## Training

### N-BaIoT — FP32 baseline

```bash
python -m iot_ids.train --dataset nbaiot --mode fp32 --epochs 5 --batch-size 512
```

### N-BaIoT — QAT model

```bash
python -m iot_ids.train --dataset nbaiot --mode qat --epochs 5 --batch-size 512
```

### IoT-23

```bash
python -m iot_ids.train --dataset iot23 --mode fp32
python -m iot_ids.train --dataset iot23 --mode qat
```

Models are saved to `models/`:
- FP32: `models/{dataset}_fp32_model.h5`
- QAT: `models/{dataset}_qat_savedmodel/` (SavedModel directory)

## Evaluation

```bash
python -m iot_ids.evaluate --dataset nbaiot --mode fp32
python -m iot_ids.evaluate --dataset nbaiot --mode qat
python -m iot_ids.evaluate --dataset iot23 --mode fp32
python -m iot_ids.evaluate --dataset iot23 --mode qat
```

Metrics (accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix) are saved to `results/{dataset}_{mode}_metrics.json`.

## TFLite conversion

```bash
# FP32 TFLite from FP32 Keras model
python -m iot_ids.quantize --dataset nbaiot --mode fp32

# FP32 + INT8 TFLite from QAT SavedModel
python -m iot_ids.quantize --dataset nbaiot --mode qat
```

Output:
- `models/{dataset}_{mode}_fp32.tflite`
- `models/{dataset}_{mode}_int8.tflite` (QAT mode only)

## Benchmarking

```bash
python -m iot_ids.benchmark --dataset nbaiot --mode qat --num-runs 100
```

Reports model size (KB) and average inference latency (ms/sample). Results saved to `results/{dataset}_{mode}_benchmark.json`.

## Original notebooks

The original Google Colab notebooks (with full cell outputs) are preserved in [`notebooks/`](../notebooks/):

- [`acnn_lstm_NBaIoT.ipynb`](../notebooks/acnn_lstm_NBaIoT.ipynb)
- [`acnn_lstm_iot23.ipynb`](../notebooks/acnn_lstm_iot23.ipynb)

These can be opened in Jupyter or uploaded to Google Colab for interactive exploration.

## Full pipeline (one command chain)

```bash
# N-BaIoT full pipeline
python -m iot_ids.train     --dataset nbaiot --mode fp32
python -m iot_ids.train     --dataset nbaiot --mode qat
python -m iot_ids.evaluate  --dataset nbaiot --mode fp32
python -m iot_ids.evaluate  --dataset nbaiot --mode qat
python -m iot_ids.quantize  --dataset nbaiot --mode fp32
python -m iot_ids.quantize  --dataset nbaiot --mode qat
python -m iot_ids.benchmark --dataset nbaiot --mode qat
```

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `FileNotFoundError` on data | Verify files are in `data/nbaiot/` or `data/iot23/` |
| TensorFlow version conflicts | Use `tensorflow==2.15.0` and `numpy<1.26.0` exactly |
| QAT SavedModel load fails | Wrap in `tfmot.quantization.keras.quantize_scope()` |
| INT8 conversion fails on LSTM | Ensure `SELECT_TF_OPS` is enabled (handled by default) |
| Out of memory | Reduce `--batch-size` to 256 or 128 |

## Console entry points

After `pip install -e .`, these commands are also available:

```bash
iot-ids-train      --dataset nbaiot --mode qat
iot-ids-evaluate   --dataset nbaiot --mode fp32
iot-ids-quantize   --dataset nbaiot --mode qat
iot-ids-benchmark  --dataset nbaiot --mode qat
```
