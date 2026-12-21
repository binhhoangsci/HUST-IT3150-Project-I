import csv
import json
from pathlib import Path
import re

import joblib
import numpy as np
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
from xgboost import XGBClassifier

from pair_utils import ordered_pair


ROOT = Path(__file__).resolve().parent
LABELS_FILE = ROOT / "Data" / "processed_labels" / "pair_summary_all.tsv"
PAIR_DATA_DIR = ROOT / "Data" / "model_dataset_final"
OUTPUT_DIR = ROOT / "Data" / "model_results" / "source_filtered"
FEATURE_COLUMNS = (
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
)
EXPERIMENTAL_SOURCES = {
    "CRISPR/CRISPRi",
    "Decipher",
    "Drug Screen",
    "GenomeRNAi",
    "High Throughput",
    "Low Throughput",
    "RNAi Screen",
}
SPLITS = ("train", "validation", "test")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def write_rows(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def parse_experimental_sources(value: str) -> set[str]:
    tokens = {
        token.strip()
        for token in re.split(r"\s*\|\|\s*|[;|]", value)
        if token.strip()
    }
    return tokens.intersection(EXPERIMENTAL_SOURCES)


def load_experimental_labels() -> tuple[dict[str, int], dict[str, dict[str, str]]]:
    labels: dict[str, int] = {}
    source_audit = {}
    for row in read_rows(LABELS_FILE):
        pair = ordered_pair(row["gene_a_id"], row["gene_b_id"])
        pair_id = f"{pair[0]}_{pair[1]}"
        if row["label_status"] not in {"SL_ONLY", "NONSL_ONLY"}:
            continue
        positive_sources = parse_experimental_sources(row["sl_sources"])
        negative_sources = parse_experimental_sources(row["nonsl_sources"])
        has_positive = bool(positive_sources)
        has_negative = bool(negative_sources)
        if has_positive == has_negative:
            continue
        labels[pair_id] = int(has_positive)
        source_audit[pair_id] = {
            "sl_experimental_sources": " || ".join(sorted(positive_sources)),
            "nonsl_experimental_sources": " || ".join(sorted(negative_sources)),
        }
    return labels, source_audit


def choose_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    if not len(thresholds):
        raise ValueError("Cannot choose an operating threshold without samples")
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
) -> dict[str, float | int]:
    predictions = (probabilities >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def build_models(train_labels: np.ndarray) -> dict[str, object]:
    negative_count = int(np.count_nonzero(train_labels == 0))
    positive_count = int(np.count_nonzero(train_labels == 1))
    if not negative_count or not positive_count:
        raise ValueError("Source-filtered training data must contain both labels")
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "XGBClassifier": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=1,
            reg_lambda=1.0,
            reg_alpha=0.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device="cpu",
            n_jobs=-1,
            random_state=42,
        ),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    eligible_labels, source_audit = load_experimental_labels()
    split_rows = {split: read_rows(PAIR_DATA_DIR / f"{split}.tsv") for split in SPLITS}
    filtered_splits: dict[str, list[dict[str, str]]] = {}
    for split, rows in split_rows.items():
        filtered_splits[split] = [
            row
            for row in rows
            if row["pair_id"] in eligible_labels
            and int(row["label"]) == eligible_labels[row["pair_id"]]
        ]
        if not filtered_splits[split]:
            raise ValueError(f"No source-filtered pairs remain in {split}")
        write_rows(
            OUTPUT_DIR / f"{split}.tsv",
            filtered_splits[split],
            list(filtered_splits[split][0]),
        )
    if any(
        {row["pair_id"] for row in filtered_splits[left]}
        .intersection(row["pair_id"] for row in filtered_splits[right])
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))
    ):
        raise ValueError("Source-filtered pair IDs cross data splits")

    source_counts = {
        split: {
            "samples": len(rows),
            "SL": sum(int(row["label"]) == 1 for row in rows),
            "NONSL": sum(int(row["label"]) == 0 for row in rows),
        }
        for split, rows in filtered_splits.items()
    }
    (OUTPUT_DIR / "source_policy.json").write_text(
        json.dumps(
            {
                "positive_or_negative_evidence_sources": sorted(
                    EXPERIMENTAL_SOURCES
                ),
                "policy": (
                    "Keep only existing non-conflicting pair labels with at "
                    "least one recognized experimental source on that label "
                    "side; discard pairs with experimental evidence on both "
                    "sides or neither side. Computational Prediction, Text "
                    "Mining, Daisy, and unknown source tags do not qualify."
                ),
                "split_counts": source_counts,
                "test_caveat": (
                    "This is a provenance sensitivity analysis on a subset "
                    "of the existing splits, not an independent holdout."
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_rows(
        OUTPUT_DIR / "source_audit.tsv",
        [
            {
                "pair_id": pair_id,
                "label": eligible_labels[pair_id],
                **source_audit[pair_id],
            }
            for pair_id in sorted(source_audit)
        ],
        [
            "pair_id",
            "label",
            "sl_experimental_sources",
            "nonsl_experimental_sources",
        ],
    )

    train_rows = filtered_splits["train"]
    validation_rows = filtered_splits["validation"]
    test_rows = filtered_splits["test"]
    x_train = np.asarray(
        [[float(row[column]) for column in FEATURE_COLUMNS] for row in train_rows]
    )
    y_train = np.asarray([int(row["label"]) for row in train_rows], dtype=np.int32)
    x_validation = np.asarray(
        [
            [float(row[column]) for column in FEATURE_COLUMNS]
            for row in validation_rows
        ]
    )
    y_validation = np.asarray(
        [int(row["label"]) for row in validation_rows], dtype=np.int32
    )
    x_test = np.asarray(
        [[float(row[column]) for column in FEATURE_COLUMNS] for row in test_rows]
    )
    y_test = np.asarray([int(row["label"]) for row in test_rows], dtype=np.int32)
    if set(y_validation) != {0, 1} or set(y_test) != {0, 1}:
        raise ValueError("Filtered validation and test splits need both classes")

    metrics_rows = []
    for name, model in build_models(y_train).items():
        model.fit(x_train, y_train)
        validation_probabilities = model.predict_proba(x_validation)[:, 1]
        threshold = choose_threshold(y_validation, validation_probabilities)
        joblib.dump(model, OUTPUT_DIR / f"{name}.joblib")
        for split, rows, labels, features in (
            ("validation", validation_rows, y_validation, x_validation),
            ("test", test_rows, y_test, x_test),
        ):
            probabilities = model.predict_proba(features)[:, 1]
            metrics_rows.append(
                {
                    "model": name,
                    "stage": split,
                    "samples": len(rows),
                    "SL": int(np.count_nonzero(labels == 1)),
                    "NONSL": int(np.count_nonzero(labels == 0)),
                    **calculate_metrics(labels, probabilities, threshold),
                }
            )
            if split == "test":
                predictions = []
                for row, label, probability in zip(rows, labels, probabilities):
                    predictions.append(
                        {
                            "pair_id": row["pair_id"],
                            "gene_a_id": row["gene_a_id"],
                            "gene_a_name": row["gene_a_name"],
                            "gene_b_id": row["gene_b_id"],
                            "gene_b_name": row["gene_b_name"],
                            "true_label": int(label),
                            "predicted_probability_sl": float(probability),
                            "predicted_label": int(probability >= threshold),
                            "threshold": threshold,
                        }
                    )
                write_rows(
                    OUTPUT_DIR / f"{name}_test_predictions.tsv",
                    predictions,
                    list(predictions[0]),
                )
    write_rows(OUTPUT_DIR / "metrics.tsv", metrics_rows, list(metrics_rows[0]))
    print(f"Source-filtered benchmark written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
