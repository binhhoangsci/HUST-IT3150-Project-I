import csv
import json
import math
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data" / "model_dataset_final"
OUTPUT_DIR = ROOT / "Data" / "model_results" / "logistic_regression"
SPLIT_FILES = {
    "train": DATA_DIR / "train.tsv",
    "validation": DATA_DIR / "validation.tsv",
    "test": DATA_DIR / "test.tsv",
}
METADATA_COLUMNS = {
    "pair_id",
    "gene_a_id",
    "gene_a_name",
    "gene_b_id",
    "gene_b_name",
    "label",
    "label_status",
}
LOGISTIC_REGRESSION_PARAMETERS = {
    "C": 1.0,
    "class_weight": "balanced",
    "fit_intercept": True,
    "l1_ratio": 0.0,
    "max_iter": 5000,
    "random_state": 42,
    "solver": "lbfgs",
    "tol": 1e-4,
}


def read_dataset(path: Path) -> tuple[list[dict[str, str]], list[str], np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tập dữ liệu: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        columns = reader.fieldnames or []
        missing_metadata = METADATA_COLUMNS.difference(columns)
        if missing_metadata:
            raise ValueError(
                f"{path.name} thiếu cột metadata: {sorted(missing_metadata)}"
            )
        feature_columns = [
            column for column in columns if column not in METADATA_COLUMNS
        ]
        if not feature_columns:
            raise ValueError(f"{path.name} không có feature")

        rows = list(reader)

    if not rows:
        raise ValueError(f"{path.name} không có mẫu")

    features = []
    labels = []
    for line_number, row in enumerate(rows, start=2):
        try:
            values = [float(row[column]) for column in feature_columns]
            label = int(row["label"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{path.name}:{line_number}: feature hoặc label không hợp lệ"
            ) from error
        if not all(math.isfinite(value) for value in values):
            raise ValueError(
                f"{path.name}:{line_number}: feature chứa giá trị không hữu hạn"
            )
        if label not in {0, 1}:
            raise ValueError(
                f"{path.name}:{line_number}: label phải là 0 hoặc 1"
            )
        features.append(values)
        labels.append(label)

    return rows, feature_columns, np.asarray(features), np.asarray(labels)


def choose_f1_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )
    if len(thresholds) == 0:
        raise ValueError("Không thể chọn ngưỡng từ validation")

    denominator = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    return float(thresholds[int(np.argmax(f1_values))])


def calculate_metrics(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, float | int]:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc_average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def write_predictions(
    path: Path,
    rows: list[dict[str, str]],
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> None:
    columns = [
        "pair_id",
        "gene_a_id",
        "gene_a_name",
        "gene_b_id",
        "gene_b_name",
        "true_label",
        "predicted_probability_sl",
        "predicted_label",
        "label_status",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for row, label, probability in zip(rows, labels, probabilities):
            writer.writerow(
                {
                    "pair_id": row["pair_id"],
                    "gene_a_id": row["gene_a_id"],
                    "gene_a_name": row["gene_a_name"],
                    "gene_b_id": row["gene_b_id"],
                    "gene_b_name": row["gene_b_name"],
                    "true_label": int(label),
                    "predicted_probability_sl": f"{probability:.12g}",
                    "predicted_label": int(probability >= threshold),
                    "label_status": row["label_status"],
                }
            )


def main() -> None:
    train_rows, feature_columns, x_train, y_train = read_dataset(
        SPLIT_FILES["train"]
    )
    validation_rows, validation_features, x_validation, y_validation = (
        read_dataset(SPLIT_FILES["validation"])
    )
    if feature_columns != validation_features:
        raise ValueError("Train và validation không có cùng thứ tự feature")
    if set(y_train) != {0, 1} or set(y_validation) != {0, 1}:
        raise ValueError("Train và validation phải có đủ hai lớp nhãn")

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(**LOGISTIC_REGRESSION_PARAMETERS),
            ),
        ]
    )
    model.fit(x_train, y_train)

    validation_probabilities = model.predict_proba(x_validation)[:, 1]
    threshold = choose_f1_threshold(y_validation, validation_probabilities)
    validation_metrics = calculate_metrics(
        y_validation, validation_probabilities, threshold
    )

    test_rows, test_features, x_test, y_test = read_dataset(SPLIT_FILES["test"])
    if feature_columns != test_features:
        raise ValueError("Train và test không có cùng thứ tự feature")
    if set(y_test) != {0, 1}:
        raise ValueError("Test phải có đủ hai lớp nhãn")
    test_probabilities = model.predict_proba(x_test)[:, 1]
    test_metrics = calculate_metrics(y_test, test_probabilities, threshold)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUTPUT_DIR / "model.joblib")
    write_predictions(
        OUTPUT_DIR / "test_predictions.tsv",
        test_rows,
        y_test,
        test_probabilities,
        threshold,
    )
    coefficients = model.named_steps["classifier"].coef_[0]
    classifier = model.named_steps["classifier"]
    scaler = model.named_steps["scaler"]
    with (OUTPUT_DIR / "feature_coefficients.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(
            [
                "feature",
                "standardized_logistic_coefficient",
                "scaler_mean",
                "scaler_scale",
            ]
        )
        writer.writerows(
            zip(feature_columns, coefficients, scaler.mean_, scaler.scale_)
        )

    model_parameters = {
        "model": "LogisticRegression",
        "scikit_learn_version": sklearn.__version__,
        "features_in_order": feature_columns,
        "n_features": len(feature_columns),
        "classifier_parameters": LOGISTIC_REGRESSION_PARAMETERS,
        "optimization": {
            "algorithm": "L-BFGS",
            "family": "limited-memory quasi-Newton",
            "uses_gradient": True,
            "uses_explicit_gradient_descent_updates": False,
            "learning_rate": "not applicable",
            "learning_rate_reason": (
                "The scikit-learn lbfgs solver has no user-configurable "
                "learning-rate parameter; step lengths are handled by the "
                "quasi-Newton optimizer."
            ),
            "not_used": ["SGD", "Momentum", "Adam", "AdamW"],
        },
        "fit_diagnostics": {
            "iterations_used": [int(value) for value in classifier.n_iter_],
        },
        "hyperparameter_search": {
            "performed": False,
            "note": (
                "C=1.0 and L2 regularization define the initial baseline; "
                "no search across classifier hyperparameters was run."
            ),
        },
        "scaler": {
            "type": "StandardScaler",
            "fit_split": "train",
            "mean": [float(value) for value in scaler.mean_],
            "scale": [float(value) for value in scaler.scale_],
        },
        "learned_parameters_on_standardized_features": {
            "intercept_b": float(classifier.intercept_[0]),
            "weights_w": {
                name: float(value)
                for name, value in zip(feature_columns, coefficients)
            },
        },
        "classification_threshold": {
            "value": threshold,
            "selected_on": "validation",
            "selection_criterion": "maximum F1",
        },
    }
    with (OUTPUT_DIR / "model_parameters.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(model_parameters, file, ensure_ascii=False, indent=2)

    report = {
        "model": "LogisticRegression",
        "features": feature_columns,
        "scikit_learn_version": sklearn.__version__,
        "train_samples": len(train_rows),
        "validation_samples": len(validation_rows),
        "test_samples": len(test_rows),
        "classifier_parameters": LOGISTIC_REGRESSION_PARAMETERS,
        "hyperparameter_search_performed": False,
        "scaling": "StandardScaler fitted on train only",
        "threshold_selection": "F1 maximization on validation",
        "validation_metrics_at_selected_threshold": validation_metrics,
        "test_metrics_at_validation_selected_threshold": test_metrics,
        "interpretation_note": (
            "The test set was used only after fitting on train and selecting "
            "the classification threshold on validation. This is a warm-start "
            "pair split; genes can occur in multiple splits."
        ),
    }
    with (OUTPUT_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print(f"Train: {len(train_rows):,} | Validation: {len(validation_rows):,}")
    print(f"Test: {len(test_rows):,} | Feature count: {len(feature_columns)}")
    print(f"Threshold selected on validation: {threshold:.6f}")
    print("Validation metrics:", validation_metrics)
    print("Test metrics:", test_metrics)
    print("Results written to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
