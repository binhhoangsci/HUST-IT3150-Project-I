import csv
import json
from pathlib import Path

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
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data" / "model_dataset_final"
OUTPUT_DIR = ROOT / "Data" / "model_results" / "xgboost"
LOGISTIC_METRICS_FILE = (
    ROOT / "Data" / "model_results" / "logistic_regression" / "metrics.json"
)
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
XGBOOST_PARAMETERS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "device": "cpu",
    "n_jobs": -1,
    "random_state": 42,
}


def read_dataset(path: Path):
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
        rows = list(reader)

    if not rows or not feature_columns:
        raise ValueError(f"{path.name} không có mẫu hoặc feature")

    try:
        x = np.asarray(
            [[float(row[column]) for column in feature_columns] for row in rows],
            dtype=np.float32,
        )
        y = np.asarray([int(row["label"]) for row in rows], dtype=np.int32)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path.name} chứa label hoặc feature không hợp lệ") from error
    if not np.isfinite(x).all():
        raise ValueError(f"{path.name} chứa feature không hữu hạn")
    if set(y) != {0, 1}:
        raise ValueError(f"{path.name} phải chứa cả hai lớp")
    return rows, feature_columns, x, y


def choose_f1_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if not len(thresholds):
        raise ValueError("Không thể chọn threshold từ validation")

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
    predictions = (probabilities >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "threshold": float(threshold),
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
    if len(set(y_train)) != 2 or len(set(y_validation)) != 2:
        raise ValueError("Train và validation phải có đủ hai lớp")

    negative_count = int(np.count_nonzero(y_train == 0))
    positive_count = int(np.count_nonzero(y_train == 1))
    scale_pos_weight = negative_count / positive_count
    parameters = {
        **XGBOOST_PARAMETERS,
        "scale_pos_weight": scale_pos_weight,
    }
    model = XGBClassifier(**parameters)
    model.fit(x_train, y_train, verbose=False)

    validation_probabilities = model.predict_proba(x_validation)[:, 1]
    threshold = choose_f1_threshold(y_validation, validation_probabilities)
    validation_metrics = calculate_metrics(
        y_validation, validation_probabilities, threshold
    )

    test_rows, test_features, x_test, y_test = read_dataset(SPLIT_FILES["test"])
    if feature_columns != test_features:
        raise ValueError("Train và test không có cùng thứ tự feature")
    test_probabilities = model.predict_proba(x_test)[:, 1]
    test_metrics = calculate_metrics(y_test, test_probabilities, threshold)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(OUTPUT_DIR / "model.json")
    joblib.dump(model, OUTPUT_DIR / "model.joblib")
    write_predictions(
        OUTPUT_DIR / "test_predictions.tsv",
        test_rows,
        y_test,
        test_probabilities,
        threshold,
    )
    importances = model.feature_importances_
    with (OUTPUT_DIR / "feature_importances.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["feature", "gain_based_importance"])
        writer.writerows(
            sorted(
                zip(feature_columns, importances),
                key=lambda item: float(item[1]),
                reverse=True,
            )
        )

    report = {
        "model": "XGBClassifier",
        "xgboost_version": xgboost.__version__,
        "scikit_learn_version": sklearn.__version__,
        "features": feature_columns,
        "train_samples": len(train_rows),
        "validation_samples": len(validation_rows),
        "test_samples": len(test_rows),
        "classifier_parameters": parameters,
        "hyperparameter_search_performed": False,
        "class_imbalance": {
            "train_negative_count": negative_count,
            "train_positive_count": positive_count,
            "scale_pos_weight": scale_pos_weight,
        },
        "threshold_selection": "F1 maximization on validation",
        "validation_metrics_at_selected_threshold": validation_metrics,
        "test_metrics_at_validation_selected_threshold": test_metrics,
        "interpretation_note": (
            "This is an untuned XGBoost baseline using the same ten features "
            "and pair splits as Logistic Regression. The test set was used "
            "only after fitting on train and selecting the threshold on "
            "validation. This is a warm-start pair split."
        ),
    }
    with (OUTPUT_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    if not LOGISTIC_METRICS_FILE.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy kết quả Logistic Regression: {LOGISTIC_METRICS_FILE}"
        )
    logistic_report = json.loads(
        LOGISTIC_METRICS_FILE.read_text(encoding="utf-8")
    )
    logistic_test = logistic_report["test_metrics_at_validation_selected_threshold"]
    comparison_columns = [
        "model",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "TP",
        "FP",
        "TN",
        "FN",
    ]
    comparison_rows = [
        {
            "model": "LogisticRegression",
            "threshold": logistic_test["threshold"],
            "accuracy": logistic_test["accuracy"],
            "precision": logistic_test["precision"],
            "recall": logistic_test["recall"],
            "f1": logistic_test["f1"],
            "TP": logistic_test["true_positive"],
            "FP": logistic_test["false_positive"],
            "TN": logistic_test["true_negative"],
            "FN": logistic_test["false_negative"],
        },
        {
            "model": "XGBoost",
            "threshold": test_metrics["threshold"],
            "accuracy": test_metrics["accuracy"],
            "precision": test_metrics["precision"],
            "recall": test_metrics["recall"],
            "f1": test_metrics["f1"],
            "TP": test_metrics["true_positive"],
            "FP": test_metrics["false_positive"],
            "TN": test_metrics["true_negative"],
            "FN": test_metrics["false_negative"],
        },
    ]
    with (OUTPUT_DIR / "test_model_comparison.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=comparison_columns, delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(comparison_rows)

    print(f"XGBoost: {xgboost.__version__}")
    print(f"Train/validation/test: {len(train_rows):,}/{len(validation_rows):,}/{len(test_rows):,}")
    print(f"Features: {len(feature_columns)}; scale_pos_weight: {scale_pos_weight:.6f}")
    print(f"Threshold selected on validation: {threshold:.6f}")
    print("XGBoost test metrics:", test_metrics)
    print("Test comparison (Logistic Regression, XGBoost):")
    for row in comparison_rows:
        print(
            f"{row['model']}: TP={row['TP']}, FP={row['FP']}, "
            f"TN={row['TN']}, FN={row['FN']}"
        )
    print("Results written to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
