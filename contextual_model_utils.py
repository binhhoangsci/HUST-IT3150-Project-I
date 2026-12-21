import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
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
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "Data" / "contextual_model_dataset"
FEATURE_COLUMNS = [
    "crispr_min",
    "crispr_max",
    "crispr_mean",
    "crispr_abs_diff",
    "expression_min",
    "expression_max",
    "expression_mean",
    "expression_abs_diff",
    "string_score",
    "string_has_recorded_edge",
]
METADATA_COLUMNS = [
    "sample_id",
    "pair_id",
    "gene_a_id",
    "gene_a_name",
    "gene_b_id",
    "gene_b_name",
    "context_model_id",
    "cell_line_name",
    "label",
    "sl_evidence_rows",
    "nonsl_evidence_rows",
]


def read_split(
    split: str,
) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray, np.ndarray]:
    path = DATASET_DIR / f"{split}.tsv"
    if not path.is_file():
        raise FileNotFoundError(f"Contextual split not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        columns = reader.fieldnames or []
        missing = set(METADATA_COLUMNS + FEATURE_COLUMNS).difference(columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Contextual split is empty: {path}")
    sample_ids = [row["sample_id"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"{path.name} contains duplicate sample_id values")
    try:
        features = np.asarray(
            [[float(row[column]) for column in FEATURE_COLUMNS] for row in rows],
            dtype=np.float64,
        )
        labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int32)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path.name} contains an invalid feature or label") from error
    if not np.isfinite(features).all():
        raise ValueError(f"{path.name} contains non-finite features")
    if set(labels) != {0, 1}:
        raise ValueError(f"{path.name} must contain both labels")
    groups = np.asarray([row["pair_id"] for row in rows], dtype=object)
    return rows, features, labels, groups


def choose_f1_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    if not len(thresholds):
        raise ValueError("Cannot choose a threshold from an empty validation set")
    denominator = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    return float(thresholds[int(np.argmax(f1_values))])


def calculate_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int | None]:
    if probabilities.shape != labels.shape or not np.isfinite(probabilities).all():
        raise ValueError("Predicted probabilities are invalid")
    predictions = (probabilities >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()
    has_both_classes = len(np.unique(labels)) == 2
    accuracy = float(accuracy_score(labels, predictions))
    return {
        "threshold": float(threshold),
        "accuracy": accuracy,
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
            if has_both_classes
            else accuracy
        ),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(labels, probabilities))
            if has_both_classes
            else None
        ),
        "average_precision": (
            float(average_precision_score(labels, probabilities))
            if has_both_classes
            else None
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def metrics_by_context(
    model_name: str,
    stage: str,
    rows: list[dict[str, str]],
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> list[dict]:
    context_indices: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        context_indices[row["context_model_id"]].append(index)
    results = []
    for model_id, indices in sorted(context_indices.items()):
        context_labels = labels[indices]
        context_probabilities = probabilities[indices]
        class_count = len(np.unique(context_labels))
        results.append(
            {
                "model": model_name,
                "stage": stage,
                "context_model_id": model_id,
                "cell_line_name": rows[indices[0]]["cell_line_name"],
                "samples": len(indices),
                "SL": int(np.count_nonzero(context_labels == 1)),
                "NONSL": int(np.count_nonzero(context_labels == 0)),
                "ranking_metrics_defined": class_count == 2,
                **calculate_metrics(
                    context_labels, context_probabilities, threshold
                ),
            }
        )
    return results


def write_predictions(
    path: Path,
    rows: list[dict[str, str]],
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> None:
    columns = [
        "sample_id",
        "pair_id",
        "gene_a_id",
        "gene_a_name",
        "gene_b_id",
        "gene_b_name",
        "context_model_id",
        "cell_line_name",
        "true_label",
        "predicted_probability_sl",
        "predicted_label",
        "threshold",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for row, label, probability in zip(rows, labels, probabilities):
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "pair_id": row["pair_id"],
                    "gene_a_id": row["gene_a_id"],
                    "gene_a_name": row["gene_a_name"],
                    "gene_b_id": row["gene_b_id"],
                    "gene_b_name": row["gene_b_name"],
                    "context_model_id": row["context_model_id"],
                    "cell_line_name": row["cell_line_name"],
                    "true_label": int(label),
                    "predicted_probability_sl": f"{probability:.12g}",
                    "predicted_label": int(probability >= threshold),
                    "threshold": f"{threshold:.12g}",
                }
            )


def write_metrics(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty metric table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_parameter_table(path: Path, rows: list[dict]) -> None:
    write_metrics(
        path,
        [
            {
                "model": row["model"],
                "parameter_type": row["parameter_type"],
                "parameter": row["parameter"],
                "value": row["value"],
            }
            for row in rows
        ],
    )


def model_parameter_rows(model_name: str, model) -> list[dict[str, str]]:
    rows = []
    if isinstance(model, Pipeline):
        scaler = model.named_steps["scaler"]
        classifier = model.named_steps["classifier"]
        for name, value in scaler.get_params(deep=False).items():
            rows.append(
                {
                    "model": model_name,
                    "parameter_type": "preprocessing",
                    "parameter": f"StandardScaler.{name}",
                    "value": str(value),
                }
            )
        for name, value in classifier.get_params(deep=False).items():
            rows.append(
                {
                    "model": model_name,
                    "parameter_type": "hyperparameter",
                    "parameter": f"LogisticRegression.{name}",
                    "value": str(value),
                }
            )
        for name, value in zip(FEATURE_COLUMNS, classifier.coef_[0]):
            rows.append(
                {
                    "model": model_name,
                    "parameter_type": "learned_coefficient",
                    "parameter": name,
                    "value": f"{value:.12g}",
                }
            )
        rows.append(
            {
                "model": model_name,
                "parameter_type": "learned_parameter",
                "parameter": "intercept",
                "value": f"{classifier.intercept_[0]:.12g}",
            }
        )
        return rows

    if isinstance(model, XGBClassifier):
        for name, value in model.get_params(deep=False).items():
            rows.append(
                {
                    "model": model_name,
                    "parameter_type": "hyperparameter",
                    "parameter": f"XGBClassifier.{name}",
                    "value": str(value),
                }
            )
        for name, value in zip(FEATURE_COLUMNS, model.feature_importances_):
            rows.append(
                {
                    "model": model_name,
                    "parameter_type": "learned_feature_importance",
                    "parameter": name,
                    "value": f"{float(value):.12g}",
                }
            )
        return rows
    raise TypeError(f"Unsupported contextual model type: {type(model).__name__}")
