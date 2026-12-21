import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
import xgboost
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "Data" / "model_dataset_final" / "test.tsv"
RESULTS_DIR = ROOT / "Data" / "model_results" / "hyperparameter_tuning"
SELECTED_PARAMETERS_FILE = RESULTS_DIR / "selected_parameters.json"
METADATA_COLUMNS = {
    "pair_id",
    "gene_a_id",
    "gene_a_name",
    "gene_b_id",
    "gene_b_name",
    "label",
    "label_status",
}


def read_test_data(
    path: Path,
) -> tuple[list[dict[str, str]], list[str], np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy test set: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        columns = reader.fieldnames or []
        if "label" not in columns:
            raise ValueError(f"{path.name} thiếu cột label")
        missing_metadata = METADATA_COLUMNS.difference(columns)
        if missing_metadata:
            raise ValueError(
                f"{path.name} thiếu metadata: {sorted(missing_metadata)}"
            )
        feature_columns = [
            column for column in columns if column not in METADATA_COLUMNS
        ]
        rows = list(reader)

    if not rows or not feature_columns:
        raise ValueError(f"{path.name} không có mẫu hoặc feature")
    pair_ids = [row["pair_id"] for row in rows]
    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError(f"{path.name} có cặp gene bị lặp")

    try:
        features = np.asarray(
            [
                [float(row[column]) for column in feature_columns]
                for row in rows
            ],
            dtype=np.float64,
        )
        labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int32)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{path.name} có feature hoặc label không hợp lệ"
        ) from error

    if not np.isfinite(features).all():
        raise ValueError(f"{path.name} có feature không hữu hạn")
    if set(labels) != {0, 1}:
        raise ValueError(f"{path.name} phải có đủ hai lớp nhãn")
    return rows, feature_columns, features, labels


def calculate_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    if probabilities.shape != labels.shape or not np.isfinite(probabilities).all():
        raise ValueError("Xác suất dự đoán không hợp lệ")

    predictions = (probabilities >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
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
    if not SELECTED_PARAMETERS_FILE.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy cấu hình đã chọn: {SELECTED_PARAMETERS_FILE}"
        )
    with SELECTED_PARAMETERS_FILE.open("r", encoding="utf-8") as file:
        selection_metadata = json.load(file)

    rows, feature_columns, features, labels = read_test_data(DATA_FILE)
    expected_features = selection_metadata.get("feature_columns")
    if feature_columns != expected_features:
        raise ValueError("Test và cấu hình tuning không có cùng thứ tự feature")

    selected_models = selection_metadata["selected_models"]
    model_files = {
        "LogisticRegression": RESULTS_DIR / "logistic_regression_selected.joblib",
        "XGBClassifier": RESULTS_DIR / "xgboost_selected.joblib",
    }
    results: dict[str, Any] = {
        "evaluation": "Post-tuning exploratory evaluation on the existing test split",
        "test_file": str(DATA_FILE.relative_to(ROOT)),
        "test_samples": int(len(labels)),
        "test_was_used_for_prior_baseline_reporting": True,
        "selected_parameters_source": str(
            SELECTED_PARAMETERS_FILE.relative_to(ROOT)
        ),
        "scikit_learn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        "caveat": (
            "The same test split was used for prior baseline reporting. "
            "These post-tuning scores are a supplementary comparison, not "
            "an untouched independent final estimate."
        ),
        "models": {},
    }

    for model_name, model_path in model_files.items():
        if not model_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy model đã refit: {model_path}")

        selection = selected_models[model_name]
        threshold = float(selection["threshold"])
        model = joblib.load(model_path)
        probabilities = np.asarray(model.predict_proba(features)[:, 1])
        metrics = calculate_metrics(labels, probabilities, threshold)

        predictions_path = RESULTS_DIR / (
            "logistic_regression_tuned_test_predictions.tsv"
            if model_name == "LogisticRegression"
            else "xgboost_tuned_test_predictions.tsv"
        )
        write_predictions(
            predictions_path,
            rows,
            labels,
            probabilities,
            threshold,
        )
        results["models"][model_name] = {
            "config_id": selection["config_id"],
            "model_parameters": selection["model_parameters"],
            "threshold": threshold,
            "cv_mean_f1": float(selection["mean_cv_f1"]),
            "cv_std_f1": float(selection["std_cv_f1"]),
            "metrics": metrics,
            "predictions_file": str(predictions_path.relative_to(ROOT)),
        }

    output_file = RESULTS_DIR / "tuned_test_evaluation.json"
    with output_file.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    for model_name, model_results in results["models"].items():
        metrics = model_results["metrics"]
        print(
            f"{model_name}: threshold={metrics['threshold']:.2f}, "
            f"accuracy={metrics['accuracy']:.4f}, "
            f"precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}, "
            f"F1={metrics['f1']:.4f}, "
            f"ROC-AUC={metrics['roc_auc']:.4f}, "
            f"AP={metrics['average_precision']:.4f}"
        )
    print(f"Saved post-tuning test metrics to {output_file}")


if __name__ == "__main__":
    main()
