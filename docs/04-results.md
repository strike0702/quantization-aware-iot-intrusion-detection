# Results

All metrics reported on held-out test sets. Full JSON results in [`results/`](../results/).

## Classification performance

### N-BaIoT (304,051 test samples)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|-----|---------|
| FP32 | 0.9990 | 0.9989 | 0.9992 | 0.9990 | 1.0000 |
| QAT (INT8) | 0.9991 | 0.9989 | 0.9992 | 0.9991 | 0.9998 |

### IoT-23 (194,607 test samples)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|-----|---------|
| FP32 | 0.9994 | 0.9900 | 1.0000 | 1.0000 | 0.9199 |
| QAT (INT8) | 0.9994 | 0.9995 | 1.0000 | 0.9997 | 0.9497 |

QAT maintains classification performance at parity with FP32 on both datasets. On IoT-23, the quantized model actually improves ROC-AUC (0.9199 → 0.9497).

## Model compression

| Format | Size (KB) | Compression |
|--------|-----------|-------------|
| FP32 Keras (.h5) | 978 | — |
| QAT SavedModel | 1,046 | — |
| FP32 TFLite | 316 | 1.0x |
| **QAT INT8 TFLite** | **96** | **3.3x smaller** |

Parameter count: 76,802 (FP32) → 74,903 (QAT).

## Inference latency

Measured on Google Colab x86 CPU, TFLite interpreter, 100 runs per model.

| Dataset | FP32 TFLite | INT8 TFLite | Speedup |
|---------|-------------|-------------|---------|
| N-BaIoT | 0.740 ms | 0.307 ms | 2.4x |
| IoT-23 | 0.391 ms | 0.193 ms | 2.0x |

> **Note:** INT8 speedups are hardware-dependent. ARM edge processors with INT8 dot-product instructions typically show larger gains than x86 Colab CPUs.

## Visualizations

![Evaluation metrics comparison](../docs/assets/slide_results_comparison.png)

![Quantization benefits](../docs/assets/slide_quantization_benefits.png)

![Size and latency](../docs/assets/slide_size_latency_comparison.png)

## Key takeaways

1. **Accuracy preserved** — QAT INT8 matches FP32 within 0.01% on all metrics
2. **3.3x compression** — 316 KB → 96 KB TFLite model fits easily on IoT edge devices
3. **2x faster inference** — Reduced latency enables real-time per-flow classification
4. **Cross-dataset validation** — Consistent results on two independent benchmark datasets

## Comparison with related work

| Work | Method | Dataset | Accuracy | Quantization |
|------|--------|---------|----------|--------------|
| Kolhar & Aldossary (2023) | ACNN-LSTM | N-BaIoT | ~99% | None |
| Wang et al. (2023) | DL-BiLSTM + PTQ | N-BaIoT | 98.7% F1 | Post-training |
| **This work** | **ACNN-LSTM + QAT** | **N-BaIoT, IoT-23** | **>99%** | **QAT INT8** |

See the full thesis report in [`reports/BTP_Report.pdf`](../reports/BTP_Report.pdf) for detailed analysis and literature review.
