# Quantization-Aware Training

Deep neural networks typically use 32-bit floating-point weights, resulting in large model sizes unsuitable for resource-constrained IoT edge devices. This project applies **Quantization-Aware Training (QAT)** to compress the ACNN-LSTM to INT8 precision while preserving detection accuracy.

## Why QAT over post-training quantization?

Post-training quantization (PTQ) applies INT8 conversion after training. For hybrid architectures with LSTM and attention layers, PTQ often causes significant accuracy degradation because:

- LSTM gates accumulate quantization error across timesteps
- Attention softmax is sensitive to reduced precision
- Small-magnitude weights in regularized layers get zeroed out

QAT simulates INT8 arithmetic **during training**, allowing the network to adapt its representations to quantization noise.

## QAT workflow

```
1. Build base model (Conv2D variant)
2. Annotate quantizable layers (Conv2D, Dense)
3. Apply quantize_apply() → fake quantization nodes inserted
4. Train with float32 gradients, int8 forward pass simulation
5. Export SavedModel → convert to TFLite INT8
6. Deploy on edge device via TFLite interpreter
```

### Fake quantization

During each forward pass, weights and activations pass through fake-quantize nodes that round to INT8 and back to float32. Gradients flow through in float32, preserving training stability.

### Representative dataset

INT8 TFLite conversion uses 100 calibration samples from the training set to determine per-tensor quantization scales and zero-points.

### TFLite conversion settings

```python
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS,  # required for LSTM
]
converter._experimental_lower_tensor_list_ops = False
```

`SELECT_TF_OPS` is required because standard TFLite built-in ops do not fully support LSTM tensor lists.

## Architectural differences (FP32 vs QAT)

The QAT model is **not** a literal copy of the FP32 graph. TensorFlow Model Optimization constraints require two substitutions:

| Component | FP32 | QAT | Reason |
|-----------|------|-----|--------|
| Convolution | `Conv1D(64/128, k=3)` | `Conv2D(64/128, k=(3,1))` | No `QuantizeConfig` for Conv1D |
| Attention pooling | `Lambda(sum)` | `GlobalAveragePooling1D` | Custom Lambda layers are not quantizable |
| Input reshape | None | `Reshape(T, 1, 1)` | Conv2D expects 4D input |

These substitutions are standard practice when quantizing CNN-LSTM hybrids with the TensorFlow Model Optimization Toolkit. Both variants share the same LSTM + attention logic and produce comparable accuracy.

![QAT model (VisualKeras)](../docs/assets/nbaiot_qat_visualkeras.png)

## Deployment results

| Format | Size | vs FP32 TFLite |
|--------|------|----------------|
| FP32 Keras (.h5) | ~978 KB | — |
| FP32 TFLite | ~316 KB | 1.0x |
| **QAT INT8 TFLite** | **96 KB** | **3.3x smaller** |

Latency was measured on Google Colab x86 CPU via the TFLite interpreter (100 runs). INT8 kernel speedups are hardware-dependent and typically more pronounced on ARM edge processors with dedicated INT8 accelerators.

![Size and latency comparison](../docs/assets/slide_size_latency_comparison.png)

## Code reference

```python
from iot_ids.models import build_qat_acnn_lstm, compile_model

model = build_qat_acnn_lstm(input_shape=(32, 1))
compile_model(model)
# ... train ...
model.save("qat_savedmodel")  # SavedModel format required for INT8 export
```

Convert to TFLite:

```bash
python -m iot_ids.quantize --dataset nbaiot --mode qat
```

Benchmark:

```bash
python -m iot_ids.benchmark --dataset nbaiot --mode qat
```
