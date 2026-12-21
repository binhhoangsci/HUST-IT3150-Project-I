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
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent
TRAIN_FILE = ROOT / "Data" / "model_dataset_final" / "train.tsv"
OUTPUT_DIR = ROOT / "Data" / "model_results" / "gene_cold_start"
N_SPLITS = 5
SEED = 42
THRESHOLD = 0.5
METADATA_COLUMNS = {
    "pair_id",
    "gene_a_id",
    "gene_a_name",
    "gene_b_id",
    "gene_b_name",
    "label",
    "label_status",
}


def read_training_data():
    if not TRAIN_FILE.is_file():
        raise FileNotFoundError(f"Training split not found: {TRAIN_FILE}")
    with TRAIN_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        columns = reader.fieldnames or []
        if "label" not in columns:
            raise ValueError(f"{TRAIN_FILE.name} has no label column")
        features = [column for column in columns if column not in METADATA_COLUMNS]
        rows = list(reader)
    if not rows or not features:
        raise ValueError("Training data is empty or has no pair features")
    try:
        x = np.asarray([[float(row[column]) for column in features] for row in rows])
        y = np.asarray([int(row["label"]) for row in rows], dtype=np.int32)
    except (TypeError, ValueError) as error:
        raise ValueError("Training split contains invalid features or labels") from error
    if not np.isfinite(x).all() or set(y) != {0, 1}:
        raise ValueError("Training split has non-finite features or missing classes")
    return rows, features, x, y


def build_models():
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
                        random_state=SEED,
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
            random_state=SEED,
        ),
    }


def calculate_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = (probabilities >= THRESHOLD).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    has_both_classes = len(np.unique(labels)) == 2
    accuracy = float(accuracy_score(labels, predictions))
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


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, feature_columns, features, labels = read_training_data()
    genes = sorted(
        {row[column] for row in rows for column in ("gene_a_id", "gene_b_id")},
        key=int,
    )
    gene_folds: dict[str, int] = {}
    splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (_, held_indices) in enumerate(splitter.split(genes)):
        for index in held_indices:
            gene_folds[genes[int(index)]] = fold

    fold_samples: dict[str, dict[str, list]] = {
        task: {
            "labels": [],
            "probabilities": [],
            "fold_ids": [],
            "rows": [],
            "models": [],
        }
        for task in ("CV2_one_unseen_gene", "CV3_two_unseen_genes")
    }
    fold_metrics = []
    for fold in range(N_SPLITS):
        held_genes = {gene for gene, gene_fold in gene_folds.items() if gene_fold == fold}
        train_indices = []
        score_indices = {
            "CV2_one_unseen_gene": [],
            "CV3_two_unseen_genes": [],
        }
        for index, row in enumerate(rows):
            gene_a, gene_b = row["gene_a_id"], row["gene_b_id"]
            a_held, b_held = gene_a in held_genes, gene_b in held_genes
            if not a_held and not b_held:
                train_indices.append(index)
            elif a_held != b_held:
                unseen_gene = gene_a if a_held else gene_b
                if gene_folds[unseen_gene] == min(
                    gene_folds[gene_a], gene_folds[gene_b]
                ):
                    score_indices["CV2_one_unseen_gene"].append(index)
            else:
                score_indices["CV3_two_unseen_genes"].append(index)
        if not train_indices:
            raise ValueError(f"Fold {fold + 1} has no training pairs")
        y_train = labels[train_indices]
        if set(y_train) != {0, 1}:
            raise ValueError(f"Fold {fold + 1} training pairs lack one class")

        for task, indices in score_indices.items():
            if not indices:
                continue
            y_score = labels[indices]
            x_train = features[train_indices]
            x_score = features[indices]
            for model_name, model in build_models().items():
                model.fit(x_train, y_train)
                probabilities = model.predict_proba(x_score)[:, 1]
                fold_samples[task]["labels"].extend(y_score.tolist())
                fold_samples[task]["probabilities"].extend(probabilities.tolist())
                fold_samples[task]["fold_ids"].extend([fold + 1] * len(indices))
                fold_samples[task]["rows"].extend([rows[index] for index in indices])
                fold_samples[task]["models"].extend([model_name] * len(indices))
                fold_metrics.append(
                    {
                        "task": task,
                        "model": model_name,
                        "fold": fold + 1,
                        "fit_pairs": len(train_indices),
                        "held_out_genes": len(held_genes),
                        **calculate_metrics(y_score, probabilities),
                    }
                )
                print(
                    f"{task} fold {fold + 1}/{N_SPLITS} {model_name}: "
                    f"heldout_pairs={len(indices)}",
                    flush=True,
                )

    write_rows = []
    predictions = []
    for task, values in fold_samples.items():
        for model_name in ("LogisticRegression", "XGBClassifier"):
            selected = [
                index
                for index, name in enumerate(values["models"])
                if name == model_name
            ]
            if not selected:
                raise ValueError(f"No out-of-fold predictions for {task}/{model_name}")
            y = np.asarray([values["labels"][index] for index in selected])
            probabilities = np.asarray(
                [values["probabilities"][index] for index in selected]
            )
            write_rows.append(
                {
                    "task": task,
                    "model": model_name,
                    "fold": "ALL_OOF",
                    "fit_pairs": "",
                    "held_out_genes": "",
                    **calculate_metrics(y, probabilities),
                }
            )
            for index in selected:
                row = values["rows"][index]
                predictions.append(
                    {
                        "task": task,
                        "model": model_name,
                        "fold": values["fold_ids"][index],
                        "pair_id": row["pair_id"],
                        "gene_a_id": row["gene_a_id"],
                        "gene_a_name": row["gene_a_name"],
                        "gene_b_id": row["gene_b_id"],
                        "gene_b_name": row["gene_b_name"],
                        "true_label": values["labels"][index],
                        "predicted_probability_sl": values["probabilities"][index],
                        "threshold": THRESHOLD,
                    }
                )
    write_rows.extend(fold_metrics)
    write_tsv(OUTPUT_DIR / "metrics.tsv", write_rows)
    write_tsv(OUTPUT_DIR / "oof_predictions.tsv", predictions)
    (OUTPUT_DIR / "metadata.json").write_text(
        json.dumps(
            {
                "training_source": "existing non-contextual train split only",
                "features": feature_columns,
                "gene_folds": N_SPLITS,
                "seed": SEED,
                "threshold": THRESHOLD,
                "model_selection": (
                    "Fixed baseline configurations; no held-out fold used for "
                    "hyperparameter or threshold selection."
                ),
                "CV2_definition": (
                    "Train pairs have neither endpoint in the held-out gene "
                    "fold. Score cross-fold pairs with exactly one held-out "
                    "gene; assign each pair to the lower of its endpoint fold "
                    "indices so it is scored once."
                ),
                "CV3_definition": (
                    "Train pairs have neither endpoint in the held-out gene "
                    "fold. Score pairs with both endpoints in that fold."
                ),
                "caveat": (
                    "These are gene cold-start diagnostics on the existing "
                    "training pool, not a fresh external benchmark. Gene folds "
                    "are not stratified by pair labels; report fold class counts."
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Gene cold-start metrics written to {OUTPUT_DIR}")


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_tsv(path: Path, rows: list[dict]) -> None:
    write_rows(path, rows)


if __name__ == "__main__":
    main()
