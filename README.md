
# Credit Default Risk — Explainable ML Pipeline

**Goal:** Train a calibrated, explainable classifier for Probability of Default (PD) with governance-ready reporting.

**Features**
- Synthetic but realistic PD dataset generator.
- Train/val/test split with cross-validated Gradient Boosting and Platt scaling.
- Model cards: ROC-AUC, calibration curve, permutation importance.
- Reproducible pipeline with unit tests.

## Quick Start
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python src/train.py
python src/evaluate.py
```
