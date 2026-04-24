# Politecnico di Torino — Machine Learning & Deep Learning Labs

Consolidated lab exercises for the **Machine Learning & Deep Learning** and related courses at Politecnico di Torino (M.Sc. Data Science).

## Structure

### `numpy-labs/` — Foundations with NumPy

Introductory labs implementing core ML algorithms from scratch with NumPy (no scikit-learn, no PyTorch).

| Lab | Topic | Method |
|-----|-------|--------|
| `lab1-linear-regression` | Linear Regression | Closed-form normal equation |
| `lab2-logistic-regression` | Logistic Regression | Gradient descent |

Both labs generate synthetic data, train the model, and save output plots.

### `pytorch-labs/` — Deep Learning with PyTorch

Weekly deep learning lab exercises using PyTorch. Topics covered:

- PyTorch tensors & autograd
- Fully-connected neural networks
- Convolutional neural networks (CNNs)
- Data loading with `torchvision`
- Image datasets (TinyImageNet)
- Model training & evaluation pipelines

Each sub-folder inside `pytorch-labs/labs/` corresponds to one weekly session.

## Setup

```bash
# NumPy labs
cd numpy-labs
pip install -r requirements.txt

# PyTorch labs
cd pytorch-labs
pip install torch torchvision matplotlib jupyter
```

## Run

```bash
# Lab 1 — Linear regression
cd numpy-labs/lab1-linear-regression
python train.py

# PyTorch labs
cd pytorch-labs/labs
jupyter notebook
```

## Course

- **Program:** M.Sc. in Data Science
- **University:** Politecnico di Torino
- **Academic year:** 2025–2026

## Author

Hesam Hadadi — M.Sc. Data Science, Politecnico di Torino.

---

> This repository consolidates two previously separate lab repositories (`mldl_lab`, `pytorch-deep-learning-labs`) into one organized project.
