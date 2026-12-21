import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent
TRAIN_FILE = ROOT / "Data" / "contextual_model_dataset" / "train.tsv"
CRISPR_FILE = ROOT / "Data" / "processed_depmap" / "crispr_effect_common_models.tsv"
EXPRESSION_FILE = (
    ROOT / "Data" / "processed_depmap" / "expression_logp1_common_models.tsv"
)
OUTPUT_DIR = ROOT / "Data" / "model_results" / "context_cold_start"
THRESHOLD = 0.5
MIN_SAMPLES_PER_CLASS = 50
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


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required data file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Input data is empty: {path}")
    return rows


def read_context_gene_values(
    path: Path,
    context_ids: set[str],
    gene_ids: set[str],
) -> dict[str, tuple[float, float]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, delimiter="\t")
        header = next(reader, None)
        if not header or header[0] != "ModelID":
            raise ValueError(f"{path.name} has an invalid feature matrix header")
        index_by_gene = {gene_id: index for index, gene_id in enumerate(header)}
        missing_genes = gene_ids.difference(index_by_gene)
        if missing_genes:
            raise ValueError(
                f"{path.name} lacks {len(missing_genes)} genes used in context data"
            )
        selected_columns = [index_by_gene[gene_id] for gene_id in sorted(gene_ids)]
        result = {}
        for row in reader:
            if not row or row[0] not in context_ids:
                continue
            values = []
            for index in selected_columns:
                value = row[index].strip()
                if not value:
                    continue
                number = float(value)
                if np.isfinite(number):
                    values.append(number)
            if not values:
                raise ValueError(
                    f"{path.name} has no finite values for ModelID {row[0]}"
                )
            result[row[0]] = (float(np.mean(values)), float(np.std(values)))
    missing_contexts = context_ids.difference(result)
    if missing_contexts:
        raise ValueError(
            f"{path.name} lacks values for contexts: {sorted(missing_contexts)}"
        )
    return result


def build_models() -> dict[str, object]:
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(random_state=42)),
            ]
        ),
        "XGBoost": XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device="cpu",
            n_jobs=-1,
            random_state=42,
        ),
    }


def calculate_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = (probabilities >= THRESHOLD).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    accuracy = float(accuracy_score(labels, predictions))
    has_both_classes = len(np.unique(labels)) == 2
    return {
        "samples": len(labels),
        "SL": int(np.count_nonzero(labels == 1)),
        "NONSL": int(np.count_nonzero(labels == 0)),
        "threshold": THRESHOLD,
        "accuracy": accuracy,
        "balanced_accuracy": (
            float(balanced_accuracy_score(labels, predictions))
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


def transform_context_features(
    rows: list[dict[str, str]],
    means: dict[str, tuple[float, float]],
    expression_means: dict[str, tuple[float, float]],
) -> np.ndarray:
    transformed = []
    for row in rows:
        crispr_mean, crispr_std = means[row["context_model_id"]]
        expression_mean, expression_std = expression_means[row["context_model_id"]]
        if crispr_std <= 0 or expression_std <= 0:
            raise ValueError(
                "Cannot standardize a context with zero genome-wide feature variance"
            )
        values = [float(row[column]) for column in FEATURE_COLUMNS]
        for index in range(3):
            values[index] = (values[index] - crispr_mean) / crispr_std
            values[index + 4] = (
                values[index + 4] - expression_mean
            ) / expression_std
        values[3] /= crispr_std
        values[7] /= expression_std
        transformed.append(values)
    return np.asarray(transformed, dtype=np.float64)


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_rows(TRAIN_FILE)
    required = set(FEATURE_COLUMNS) | {
        "pair_id",
        "gene_a_id",
        "gene_b_id",
        "context_model_id",
        "cell_line_name",
        "label",
    }
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"Contextual training data lacks columns: {sorted(missing)}")
    contexts = sorted({row["context_model_id"] for row in rows})
    genes = {
        gene_id
        for row in rows
        for gene_id in (row["gene_a_id"], row["gene_b_id"])
    }
    crispr_stats = read_context_gene_values(CRISPR_FILE, set(contexts), genes)
    expression_stats = read_context_gene_values(EXPRESSION_FILE, set(contexts), genes)
    context_rows = {
        context: [row for row in rows if row["context_model_id"] == context]
        for context in contexts
    }
    eligible_contexts = []
    excluded_contexts = []
    for context in contexts:
        counts = {
            label: sum(int(row["label"]) == label for row in context_rows[context])
            for label in (0, 1)
        }
        if min(counts.values()) >= MIN_SAMPLES_PER_CLASS:
            eligible_contexts.append(context)
        else:
            excluded_contexts.append(
                {
                    "context_model_id": context,
                    "cell_line_name": context_rows[context][0]["cell_line_name"],
                    "samples": len(context_rows[context]),
                    "SL": counts[1],
                    "NONSL": counts[0],
                    "reason": (
                        "one class absent"
                        if 0 in counts.values()
                        else f"class count below {MIN_SAMPLES_PER_CLASS}"
                    ),
                }
            )
    if not eligible_contexts:
        raise ValueError("No context has both labels in the training split")

    raw_features = np.asarray(
        [[float(row[column]) for column in FEATURE_COLUMNS] for row in rows],
        dtype=np.float64,
    )
    normalized_features = transform_context_features(
        rows, crispr_stats, expression_stats
    )
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int32)
    if not np.isfinite(raw_features).all() or not np.isfinite(normalized_features).all():
        raise ValueError("Contextual feature matrix contains non-finite values")

    results = []
    predictions = []
    for context in eligible_contexts:
        test_indices = [
            index
            for index, row in enumerate(rows)
            if row["context_model_id"] == context
        ]
        test_pairs = {rows[index]["pair_id"] for index in test_indices}
        train_indices = [
            index
            for index, row in enumerate(rows)
            if row["context_model_id"] != context
        ]
        pairs_seen_outside_context = test_pairs.intersection(
            rows[index]["pair_id"] for index in train_indices
        )
        pair_disjoint_indices = [
            index
            for index in train_indices
            if rows[index]["pair_id"] not in test_pairs
        ]
        if len(pair_disjoint_indices) == 0:
            raise ValueError(f"No pair-disjoint training rows for {context}")
        if set(labels[pair_disjoint_indices]) != {0, 1}:
            raise ValueError(f"Pair-disjoint training split lacks a class for {context}")

        for overlap_policy, fit_indices in (
            ("context_only", train_indices),
            ("context_and_pair_disjoint", pair_disjoint_indices),
        ):
            if set(labels[fit_indices]) != {0, 1}:
                raise ValueError(
                    f"Training data lacks a class for {context}/{overlap_policy}"
                )
            for feature_policy, feature_matrix in (
                ("raw", raw_features),
                ("within_context_zscore", normalized_features),
            ):
                for model_name, model in build_models().items():
                    model.fit(feature_matrix[fit_indices], labels[fit_indices])
                    probabilities = model.predict_proba(
                        feature_matrix[test_indices]
                    )[:, 1]
                    test_labels = labels[test_indices]
                    metadata = {
                        "aggregation": "per_context",
                        "contexts_evaluated": 1,
                        "context_model_id": context,
                        "cell_line_name": context_rows[context][0]["cell_line_name"],
                        "overlap_policy": overlap_policy,
                        "feature_policy": feature_policy,
                        "model": model_name,
                        "fit_samples": len(fit_indices),
                        "test_pairs_seen_in_fit": len(
                            pairs_seen_outside_context
                            if overlap_policy == "context_only"
                            else set()
                        ),
                        **calculate_metrics(test_labels, probabilities),
                    }
                    results.append(metadata)
                    for row, label, probability in zip(
                        (rows[index] for index in test_indices),
                        test_labels,
                        probabilities,
                    ):
                        predictions.append(
                            {
                                "context_model_id": context,
                                "cell_line_name": row["cell_line_name"],
                                "overlap_policy": overlap_policy,
                                "feature_policy": feature_policy,
                                "model": model_name,
                                "pair_id": row["pair_id"],
                                "gene_a_id": row["gene_a_id"],
                                "gene_a_name": row["gene_a_name"],
                                "gene_b_id": row["gene_b_id"],
                                "gene_b_name": row["gene_b_name"],
                                "true_label": int(label),
                                "predicted_probability_sl": float(probability),
                                "threshold": THRESHOLD,
                            }
                        )
                    print(
                        f"{context} {overlap_policy} {feature_policy} "
                        f"{model_name}: test_pairs={len(test_indices)}",
                        flush=True,
                    )

    summary_fields = (
        "samples",
        "SL",
        "NONSL",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
    )
    grouped_results = {}
    for row in results:
        key = (row["overlap_policy"], row["feature_policy"], row["model"])
        grouped_results.setdefault(key, []).append(row)
    for (overlap_policy, feature_policy, model_name), group in grouped_results.items():
        macro = {
            "aggregation": "macro_context_mean",
            "contexts_evaluated": len(group),
            "context_model_id": "MACRO_MEAN",
            "cell_line_name": "unweighted mean over held-out contexts",
            "overlap_policy": overlap_policy,
            "feature_policy": feature_policy,
            "model": model_name,
            "fit_samples": round(
                sum(int(row["fit_samples"]) for row in group) / len(group)
            ),
            "test_pairs_seen_in_fit": "",
            "threshold": THRESHOLD,
        }
        for field in summary_fields:
            values = [float(row[field]) for row in group]
            if field in {"samples", "SL", "NONSL"}:
                macro[field] = int(sum(values))
            else:
                macro[field] = round(sum(values) / len(values), 6)
        tn = [int(row["tn"]) for row in group]
        fp = [int(row["fp"]) for row in group]
        fn = [int(row["fn"]) for row in group]
        tp = [int(row["tp"]) for row in group]
        macro.update(
            {
                "tn": sum(tn),
                "fp": sum(fp),
                "fn": sum(fn),
                "tp": sum(tp),
            }
        )
        results.append(macro)

    write_rows(OUTPUT_DIR / "metrics.tsv", results)
    write_rows(OUTPUT_DIR / "predictions.tsv", predictions)
    (OUTPUT_DIR / "metadata.json").write_text(
        json.dumps(
            {
                "training_source": str(TRAIN_FILE.relative_to(ROOT)),
                "held_out_contexts": [
                    {
                        "context_model_id": context,
                        "cell_line_name": context_rows[context][0]["cell_line_name"],
                        "samples": len(context_rows[context]),
                        "SL": sum(
                            int(row["label"]) == 1 for row in context_rows[context]
                        ),
                        "NONSL": sum(
                            int(row["label"]) == 0 for row in context_rows[context]
                        ),
                    }
                    for context in eligible_contexts
                ],
                "excluded_contexts": excluded_contexts,
                "minimum_samples_per_class": MIN_SAMPLES_PER_CLASS,
                "feature_columns": FEATURE_COLUMNS,
                "within_context_zscore": (
                    "Unsupervised per-context z-score of each gene's CRISPR and "
                    "expression using mean/std across genes in the matching "
                    "processed DepMap feature matrix. Pair min/max/mean are "
                    "affine-transformed; pair absolute differences are divided "
                    "by the same standard deviation. Labels are not used."
                ),
                "overlap_policies": {
                    "context_only": (
                        "Hold out the entire context, while allowing the same "
                        "gene pair to appear in other contexts in training."
                    ),
                    "context_and_pair_disjoint": (
                        "Hold out the entire context and remove every pair from "
                        "the training data if it occurs in the held-out context."
                    ),
                },
                "threshold": THRESHOLD,
                "threshold_selection": "Fixed at 0.5; no held-out labels are used to choose it.",
                "test_scope": (
                    "Only contexts with both labels in the existing train split "
                    "are evaluated. This remains an exploratory contextual "
                    "generalization diagnostic, not an external validation."
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Context cold-start results written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
