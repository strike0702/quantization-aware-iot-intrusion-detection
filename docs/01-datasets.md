# Datasets

This project evaluates the ACNN-LSTM intrusion detection model on two benchmark IoT security datasets.

## N-BaIoT

The [N-BaIoT dataset](https://www.kaggle.com/datasets/avneets2103/type-data-nbaiot-processed) contains network traffic from nine real IoT devices (doorbells, webcams, baby monitors) infected with Mirai and Bashlite botnets.

| Property | Value |
|----------|-------|
| Original features | 115 per flow |
| After PCA | 32 components |
| Task | Binary (Benign vs Attack) |
| Train / Val / Test | 496,613 / 212,836 / 304,051 |

### Preprocessing

1. **Normalization** — Min-Max scaling on numerical features
2. **Dimensionality reduction** — PCA from 115 to 32 components
3. **Label mapping** — All attack types consolidated to a single "Attack" class
4. **Reshape** — Feature vectors arranged as `(32, 1)` sequences for Conv1D input

![N-BaIoT class distribution](assets/nbaiot_class_distribution.png)

### Expected file layout

```
data/nbaiot/
  TrainDx.csv   TrainDy.csv
  ValDx.csv     ValDy.csv
  TestDx.csv    TestDy.csv
```

---

## IoT-23

The [IoT-23 dataset](https://www.stratosphereips.org/datasets-iot23) contains labeled NetFlow records from 23 scenarios (20 malicious, 3 benign), with over 325 million labeled flows representing DDoS, botnet, and port-scan attacks.

| Property | Value |
|----------|-------|
| Original features | 24 (8 numeric + 16 one-hot) |
| After PCA + one-hot | 20 (4 PCA + 16 categorical) |
| Task | Binary (two attack subtypes) |
| Train / Val / Test | 622,741 / 155,686 / 194,607 |

### Preprocessing

1. **Categorical encoding** — One-hot encoding for protocol type and connection state
2. **Standardization** — `StandardScaler` on 8 numeric columns
3. **PCA** — 4 components retaining 95.89% variance
4. **Class filtering** — Two classes retained: `PartOfAHorizontalPortScan` and `C&C-HeartBeat`
5. **Stratified split** — 64% train / 16% val / 20% test
6. **Reshape** — Feature vectors arranged as `(20, 1)` sequences

![IoT-23 class distribution (full dataset)](assets/iot23_class_distribution.png)
![PCA explained variance](assets/iot23_pca_explained_variance.png)

### Expected file layout

```
data/iot23/
  IoT23_processed.csv
```

---

## Data download

Neither dataset is bundled in this repository due to size. Download and place files in the `data/` directory as shown above.

- **N-BaIoT (processed):** [Kaggle](https://www.kaggle.com/datasets/avneets2103/type-data-nbaiot-processed)
- **IoT-23:** [Stratosphere IPS](https://www.stratosphereips.org/datasets-iot23)
