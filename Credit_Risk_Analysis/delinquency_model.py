"""Train and evaluate a delinquency-risk screening model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "Delinquent_Account"
NUMERIC_FEATURES = [
    "Income",
    "Credit_Score",
    "Credit_Utilization",
    "Missed_Payments",
    "Loan_Balance",
    "Debt_to_Income_Ratio",
    "Account_Tenure",
]
PAYMENT_HISTORY_FEATURES = [f"Month_{month}" for month in range(1, 7)]
FEATURES = NUMERIC_FEATURES + PAYMENT_HISTORY_FEATURES
REQUIRED_COLUMNS = FEATURES + [
    TARGET,
    "Customer_ID",
    "Age",
    "Location",
    "Employment_Status",
]


def build_model() -> Pipeline:
    """Create preprocessing and a regularized, class-weighted logistic model."""
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "payment_history",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                PAYMENT_HISTORY_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessing),
            (
                "classifier",
                LogisticRegression(
                    C=0.1,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )


def validate_data(data: pd.DataFrame) -> None:
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    if data[TARGET].isna().any():
        raise ValueError(f"{TARGET} contains missing values.")
    observed_labels = set(data[TARGET].unique())
    if observed_labels != {0, 1}:
        raise ValueError(f"{TARGET} must contain both binary labels 0 and 1.")


def calculate_metrics(
    actual: pd.Series, probabilities: Any, threshold: float
) -> dict[str, Any]:
    predicted = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probabilities)),
        "pr_auc": float(average_precision_score(actual, probabilities)),
        "brier_score": float(brier_score_loss(actual, probabilities)),
        "confusion_matrix": {
            "true_negative": int(matrix[0, 0]),
            "false_positive": int(matrix[0, 1]),
            "false_negative": int(matrix[1, 0]),
            "true_positive": int(matrix[1, 1]),
        },
    }


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def audit_groups(
    data: pd.DataFrame,
    actual: pd.Series,
    predicted: pd.Series,
    test_indices: pd.Index,
) -> dict[str, Any]:
    employment = (
        data.loc[test_indices, "Employment_Status"]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({"emp": "employed"})
    )
    groups = {
        "age_band": pd.cut(
            data.loc[test_indices, "Age"],
            bins=[17, 39, 59, float("inf")],
            labels=["18-39", "40-59", "60+"],
        ).astype("string"),
        "location": data.loc[test_indices, "Location"].astype("string"),
        "employment_status_normalized": employment.astype("string"),
    }

    audits: dict[str, Any] = {}
    for group_name, labels in groups.items():
        group_results = []
        for label, indices in labels.groupby(labels, dropna=False).groups.items():
            group_actual = actual.loc[indices]
            group_predicted = predicted.loc[indices]
            positives = int(group_actual.sum())
            negatives = int(len(group_actual) - positives)
            predicted_positive = int(group_predicted.sum())
            group_results.append(
                {
                    "group": str(label),
                    "n": int(len(indices)),
                    "actual_positive_n": positives,
                    "predicted_positive_rate": _rate(
                        predicted_positive, len(indices)
                    ),
                    "true_positive_rate": _rate(
                        int(((group_actual == 1) & (group_predicted == 1)).sum()),
                        positives,
                    ),
                    "false_positive_rate": _rate(
                        int(((group_actual == 0) & (group_predicted == 1)).sum()),
                        negatives,
                    ),
                }
            )

        disparities = {}
        for metric in (
            "predicted_positive_rate",
            "true_positive_rate",
            "false_positive_rate",
        ):
            values = [
                row[metric] for row in group_results if row[metric] is not None
            ]
            disparities[metric + "_max_minus_min"] = (
                max(values) - min(values) if values else None
            )
        audits[group_name] = {
            "groups": group_results,
            "disparities": disparities,
        }
    return audits


def evaluate(workbook: Path) -> dict[str, Any]:
    data = pd.read_excel(workbook)
    validate_data(data)
    features = data[FEATURES]
    target = data[TARGET].astype(int)

    train_indices, test_indices = train_test_split(
        data.index,
        test_size=0.25,
        random_state=42,
        stratify=target,
    )
    train_features = features.loc[train_indices]
    test_features = features.loc[test_indices]
    train_target = target.loc[train_indices]
    test_target = target.loc[test_indices]

    model = build_model()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "brier_score": "neg_brier_score",
    }
    cv_results = cross_validate(
        model, train_features, train_target, cv=cv, scoring=cv_scoring
    )
    cv_summary = {}
    for metric in cv_scoring:
        scores = cv_results[f"test_{metric}"]
        if metric == "brier_score":
            scores = -scores
        cv_summary[metric] = {
            "mean": float(scores.mean()),
            "std": float(scores.std()),
        }

    model.fit(train_features, train_target)
    probabilities = model.predict_proba(test_features)[:, 1]
    threshold = 0.5
    predicted = pd.Series(
        (probabilities >= threshold).astype(int), index=test_indices
    )

    baseline = DummyClassifier(strategy="prior")
    baseline.fit(train_features, train_target)
    baseline_probabilities = baseline.predict_proba(test_features)[:, 1]

    return {
        "workbook": workbook.name,
        "rows": int(len(data)),
        "positive_labels": int(target.sum()),
        "positive_label_rate": float(target.mean()),
        "train_rows": int(len(train_indices)),
        "test_rows": int(len(test_indices)),
        "model": "regularized logistic regression (class_weight=balanced)",
        "features": FEATURES,
        "excluded_from_training": [
            "Customer_ID",
            "Age",
            "Location",
            "Employment_Status",
            "Credit_Card_Type",
            TARGET,
        ],
        "test_metrics": calculate_metrics(test_target, probabilities, threshold),
        "majority_baseline_test_metrics": calculate_metrics(
            test_target, baseline_probabilities, 0.5
        ),
        "five_fold_training_cv": cv_summary,
        "fairness_audit": audit_groups(
            data, target.loc[test_indices], predicted, test_indices
        ),
        "limitations": [
            "A single small dataset and holdout are not evidence of deployment reliability.",
            "Group metrics are descriptive and may be unstable for small subgroup counts.",
            "Confirm that payment-history fields precede the target observation period.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workbook",
        type=Path,
        default=Path(__file__).with_name("Delinquency_prediction_dataset.xlsx"),
        help="Path to the Excel workbook (default: workbook beside this script).",
    )
    args = parser.parse_args()
    if not args.workbook.is_file():
        raise FileNotFoundError(f"Workbook not found: {args.workbook}")
    print(json.dumps(evaluate(args.workbook), indent=2))


if __name__ == "__main__":
    main()
