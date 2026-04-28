# MAGIC Gamma Telescope — Binary Classification

A machine learning project that classifies high-energy gamma particles vs. hadronic background using the MAGIC04 dataset from the UCI Machine Learning Repository.

## Dataset

**Source:** [UCI Machine Learning Repository — MAGIC Gamma Telescope](http://archive.ics.uci.edu/ml)  
**Donated by:** P. Savicky, Institute of Computer Science, AS of CR, Czech Republic

The dataset contains 10 continuous features derived from simulated telescope imaging, with a binary target class:
- `g` → **gamma** (signal) → encoded as `1`
- `h` → **hadron** (background) → encoded as `0`

| Feature | Description |
|--------|-------------|
| fLength | Major axis of ellipse |
| fWidth | Minor axis of ellipse |
| fSize | 10-log of sum of content of all pixels |
| fConc | Ratio of sum of two highest pixels over fSize |
| fConc1 | Ratio of highest pixel over fSize |
| fAsym | Distance from highest pixel to center |
| fM3Long | 3rd root of third moment along major axis |
| fM3Trans | 3rd root of third moment along minor axis |
| fAlpha | Angle of major axis with vector to origin |
| fDist | Distance from origin to center of ellipse |

## Project Structure

```
SIC-Project/
│
├── code.ipynb        # Main notebook with EDA, preprocessing, and model training
└── magic04.data      # Dataset file (UCI)
```

## Workflow

1. **Exploratory Data Analysis** — Histogram plots of each feature split by class
2. **Preprocessing** — StandardScaler normalization + RandomOverSampler to handle class imbalance
3. **Train/Validation/Test Split** — 60% / 20% / 20%
4. **Model Training & Evaluation** — Four classical ML models + a tuned Neural Network

## Models & Results

| Model | Accuracy |
|-------|----------|
| K-Nearest Neighbors (k=5) | 81% |
| Naive Bayes | 71% |
| Logistic Regression | 77% |
| Support Vector Machine | 86% |
| **Neural Network (best)** | **87%** |

### Neural Network Details

A TensorFlow/Keras Sequential model with:
- 2 hidden Dense layers (ReLU activation)
- Dropout regularization
- Sigmoid output layer (binary classification)
- Hyperparameter grid search over nodes `[16, 32, 64]`, dropout `[0, 0.2]`, learning rates `[0.01, 0.005, 0.001]`, and batch sizes `[32, 64, 128]`
- Best model selected by lowest validation loss over 100 epochs

## Requirements

```bash
pip install numpy pandas matplotlib scikit-learn imbalanced-learn tensorflow
```

## Usage

1. Download `magic04.data` from the [UCI Repository](http://archive.ics.uci.edu/ml/datasets/MAGIC+Gamma+Telescope) and place it in the project root.
2. Open `code.ipynb` in Jupyter Notebook or Google Colab.
3. Run all cells sequentially.

## References

Dua, D. and Graff, C. (2019). *UCI Machine Learning Repository*. Irvine, CA: University of California, School of Information and Computer Science.
