# Neural Network Loan Default Prediction

A Python machine learning project comparing logistic regression and a multilayer
perceptron (MLP) on a course dataset. The goal is to predict the binary
`loan_status` label and measure how often each model correctly identifies defaults.

## Run the demo

Use Python 3.12. From the repository directory, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py data/synthetic_loans.csv
```

The included CSV contains 800 fictional loan records generated with a fixed
random seed. Default labels were sampled from a rule using simulated loan
burden, grade, and prior default status. Some employment lengths and interest
rates are missing to exercise imputation. The demo prints metrics for the
synthetic data and gives you a quick way to verify the pipeline.

## Held-out results on the course dataset

| Model | Accuracy | Default precision | Default recall | Default F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 86.32% | 75.50% | 55.48% | 0.6396 | 0.8689 | 0.7201 |
| MLP (128, 64), tanh | 92.23% | 92.66% | 70.05% | 0.7979 | 0.9165 | 0.8597 |

The MLP found 1,490 of the 2,127 defaults in the test set and missed 637.
It flagged 118 non-defaults as defaults at the default classification threshold.

## Run with the course workbook

Use Python 3.12 and a local copy of the ITD 140 course workbook
(`ITD140_FinalProjectDataSet.xlsx`). The workbook was supplied separately
for the course. The script expects the loan, borrower, and credit-history
columns listed in `train.py`, plus a binary `loan_status` column with
`1` for default.

```bash
python train.py /path/to/ITD140_FinalProjectDataSet.xlsx
```

The script prints default rates by loan grade and intent, validation scores,
test metrics, and confusion matrices.

## Evaluation

1. Drop exact duplicate rows and exclude records with age above 80 or
   employment length above 60 years. Keep missing employment values for imputation.
2. Reserve a stratified 30% test set. Split the remaining 70% into 18,147
   training and 4,537 validation rows. The test set has 9,723 rows.
3. Fit imputation, scaling, and categorical encoding inside each pipeline
   using only the data that pipeline trains on. Select the MLP architecture
   and activation by default-class F1 on the validation set.
4. Refit logistic regression and the selected MLP pipeline on the combined
   training and validation data. Evaluate both on the same held-out test set.
   Compute ROC-AUC and average precision from predicted probabilities.

These results describe one random split of a course dataset. Performance on
future borrowers and across borrower groups was outside the scope of this
classroom experiment.
