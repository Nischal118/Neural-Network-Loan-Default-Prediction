"""Train and evaluate loan default classifiers on a local CSV or Excel dataset."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "loan_status"
NUMERIC = [
    "person_age", "person_income", "person_emp_length", "loan_amnt",
    "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length",
]
CATEGORICAL = [
    "person_home_ownership", "loan_intent", "loan_grade",
    "cb_person_default_on_file",
]


def load_data(path):
    if path.suffix.lower() == ".csv":
        data = pd.read_csv(path)
    else:
        data = pd.read_excel(path)
    columns = NUMERIC + CATEGORICAL + [TARGET]
    missing = sorted(set(columns) - set(data.columns))
    if missing:
        raise ValueError(f"Missing dataset columns: {', '.join(missing)}")

    data = data[columns].drop_duplicates()
    if not data[TARGET].isin([0, 1]).all():
        raise ValueError("loan_status must contain only 0 (non-default) or 1 (default).")

    # Keep missing employment lengths so the training pipeline can impute them.
    return data.loc[
        ~data["person_age"].gt(80) & ~data["person_emp_length"].gt(60)
    ].copy()


def make_pipeline(classifier):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def evaluate(model, features, labels):
    predicted = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    scores = {
        "Accuracy": accuracy_score(labels, predicted),
        "Precision": precision_score(labels, predicted, zero_division=0),
        "Recall": recall_score(labels, predicted, zero_division=0),
        "F1": f1_score(labels, predicted, zero_division=0),
        "ROC-AUC": roc_auc_score(labels, probabilities),
        "Avg. precision": average_precision_score(labels, probabilities),
    }
    return scores, confusion_matrix(labels, predicted, labels=[0, 1])


def make_mlp(layers, activation):
    return MLPClassifier(
        hidden_layer_sizes=layers,
        activation=activation,
        solver="adam",
        alpha=0.001,
        max_iter=250,
        early_stopping=True,
        random_state=SEED,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="Path to the input .csv or .xlsx dataset")
    args = parser.parse_args()
    data = load_data(args.workbook)
    features = data.drop(columns=TARGET)
    labels = data[TARGET]

    # Hold the test set aside until the model configuration is selected.
    x_dev, x_test, y_dev, y_test = train_test_split(
        features, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_dev, y_dev, test_size=0.20, stratify=y_dev, random_state=SEED
    )

    print(f"Rows after cleaning: {len(data):,}")
    print(f"Default share: {labels.mean():.2%}")
    print(f"Training / validation / test: {len(y_train):,} / {len(y_val):,} / {len(y_test):,}")
    for group in ["loan_grade", "loan_intent"]:
        rates = x_train.assign(loan_status=y_train).groupby(group)[TARGET].agg(["size", "mean"])
        print(f"\nTraining default rate by {group}")
        print(rates.rename(columns={"size": "Loans", "mean": "Default rate"}).round(4))

    configs = [
        ((64, 32), "relu"),
        ((128, 64), "relu"),
        ((128, 64), "tanh"),
    ]
    validation = {}
    for layers, activation in configs:
        model = make_pipeline(make_mlp(layers, activation))
        model.fit(x_train, y_train)
        validation[(layers, activation)], _ = evaluate(model, x_val, y_val)

    # Select for the quality of positive-class predictions at the default threshold.
    best = max(validation, key=lambda config: validation[config]["F1"])
    print("\nValidation scores")
    validation_table = pd.DataFrame({str(key): value for key, value in validation.items()}).T
    print(validation_table.to_string(float_format=lambda score: f"{score:.4f}"))
    print(f"Selected MLP: {best}")

    classifiers = {
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Selected MLP": make_mlp(*best),
    }
    test_scores = {}
    for name, classifier in classifiers.items():
        model = make_pipeline(classifier)
        model.fit(x_dev, y_dev)
        test_scores[name], matrix = evaluate(model, x_test, y_test)
        print(f"\n{name} confusion matrix (rows actual, columns predicted, order 0/1)")
        print(matrix)

    print("\nHeld-out test scores")
    print(pd.DataFrame(test_scores).T.to_string(float_format=lambda score: f"{score:.4f}"))


if __name__ == "__main__":
    main()
