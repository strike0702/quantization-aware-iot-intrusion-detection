# Model Architecture

The core model is an **Attention-enhanced Convolutional Neural Network with LSTM (ACNN-LSTM)**, based on the architecture proposed by [Kolhar & Aldossary (2023)](https://doi.org/10.32604/cmc.2023.042726), extended with Quantization-Aware Training for edge deployment.

## Overview

```
Input (T, 1)
  │
  ├─ Conv1D(64, k=3) → MaxPool(2) → Dropout(0.3)
  ├─ Conv1D(128, k=3) → MaxPool(2) → Dropout(0.3)
  ├─ LSTM(64, return_sequences=True)
  ├─ Attention: Dense(1) → Softmax → weighted sum
  ├─ BatchNormalization
  ├─ Dense(32, ReLU) → Dropout(0.5)
  └─ Dense(1, Sigmoid) → Benign / Attack
```

Where `T` is the sequence length (32 for N-BaIoT, 20 for IoT-23).

## Component details

### Input layer

Each sample is a fixed-size feature vector (PCA-reduced network flow statistics) reshaped to `(timesteps, 1)`. This treats each PCA component as a pseudo-timestep, enabling the CNN and LSTM to extract spatial and sequential patterns from engineered features rather than raw packet captures.

### CNN blocks

Two Conv1D blocks extract local feature correlations:

| Block | Filters | Kernel | Pooling | Dropout | Regularization |
|-------|---------|--------|---------|---------|----------------|
| 1 | 64 | 3 | MaxPool(2) | 0.3 | L2 (0.001) |
| 2 | 128 | 3 | MaxPool(2) | 0.3 | L2 (0.001) |

### LSTM layer

A 64-unit LSTM with `return_sequences=True` models dependencies across the downsampled sequence. Recurrent L2 regularization (0.001) prevents overfitting on the large training sets.

### Attention mechanism

Rather than using the final LSTM hidden state, an additive attention layer computes per-timestep importance scores:

1. `Dense(1)` produces a scalar score for each timestep
2. `Softmax(axis=1)` normalizes scores into attention weights
3. Element-wise multiply with LSTM outputs, then sum → context vector

This allows the model to focus on the most discriminative feature positions for each sample.

### Classification head

BatchNormalization stabilizes the context vector, followed by Dense(32) + Dropout(0.5) and a sigmoid output neuron for binary classification.

## Model size

| Variant | Parameters | Keras size |
|---------|-----------|------------|
| FP32 ACNN-LSTM | 76,802 | ~978 KB |
| QAT ACNN-LSTM | 74,903 | ~1,046 KB |

## Visualizations

![FP32 model architecture (Keras plot_model)](../docs/assets/nbaiot_fp32_plot_model.png)

![FP32 model (VisualKeras)](../docs/assets/nbaiot_fp32_visualkeras.png)

![QAT model architecture](../docs/assets/nbaiot_qat_plot_model.png)

## Hyperparameters

| Component | Setting |
|-----------|---------|
| CNN filters | 64, 128 |
| CNN kernel size | 3 |
| CNN activation | ReLU |
| Pooling | MaxPool(2) |
| Dropout | 0.3 (CNN), 0.5 (Dense) |
| LSTM units | 64 |
| Attention | Dense(1) score + Softmax |
| Dense units | 32 |
| Output activation | Sigmoid |
| Optimizer | Adam (lr=0.001) |
| Batch size | 512 |
| Loss | Binary cross-entropy |

## Code reference

The FP32 builder lives in `src/iot_ids/models.py`:

```python
from iot_ids.models import build_acnn_lstm, compile_model

model = build_acnn_lstm(input_shape=(32, 1))
compile_model(model)
```

See [03-quantization.md](03-quantization.md) for the QAT variant's architectural differences.
