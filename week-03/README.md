# Week 03 – Supervised Prediction Comparison

## Classification
- Dataset: built-in scikit-learn Wine dataset.
- Features: 13 numeric chemical measurements.
- Target: wine class (three categories).
- Compare Logistic Regression, KNN (k=5), and RBF SVM.
- Each classifier uses `StandardScaler` inside a pipeline.
- Select using validation accuracy, then refit on development data and evaluate on held-out examples.

## Regression
- Dataset: 18 self-created fictional rows.
- Feature: hours studied. Target: practice-test score.
- Compare Dummy Regressor, Linear Regression, and degree-2 Polynomial Regression on the same development/held-out split.
- Metrics: MAE, MSE, and R-squared.

## Classification vs regression
Classification predicts a category/label (wine class). Regression predicts a numeric quantity (practice-test score), which may be decimal.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python walkthrough\walkthrough.py
python independent_task\classification.py
python independent_task\regression.py
```

## Data provenance
Wine data comes from `sklearn.datasets.load_wine` (built-in teaching dataset). Regression data is a fictional 18-row dataset defined in `independent_task/regression.py`.

## Observations and limits
Validation accuracy is used for classifier selection; the held-out test set is kept separate until final evaluation. Regression models are evaluated on identical held-out rows. Polynomial regression can model curvature but may overfit small datasets. These teaching-data results do not imply performance on unrelated real deployments.

## Boundary checks
The scripts check empty inputs; regression also checks single, zero, negative, and duplicate feature values.

## Sheet 5 walkthrough status
The Sheet 5 source was not available when this project was prepared. `walkthrough.py` is clearly labelled as a temporary demonstration, not an exact reproduction. Replace its sample data/code with the exact Sheet 5 walkthrough when the sheet is provided.


## Execution check
- `walkthrough/walkthrough.py`: passed (exit code 0).
- `independent_task/classification.py`: passed (exit code 0).
- `independent_task/regression.py`: passed (exit code 0).
