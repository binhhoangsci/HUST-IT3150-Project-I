import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
import xgboost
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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from contextual_model_utils import metrics_by_context


ROOT = Path(__file__).resolve().parent
NONCONTEXT_DATA_DIR = ROOT / "Data" / "model_dataset_final"
CONTEXT_DATA_DIR = ROOT / "Data" / "contextual_model_dataset"
OUTPUT_DIR = ROOT / "Data" / "model_results" / "five_feature_models"
FEATURE_COLUMNS = [
    "crispr_min",
    "crispr_max",
    "expression_min",
    "expression_max",
    "string_score",
]
METADATA_COLUMNS = {
    "sample_id",
    "pair_id",
    "gene_a_id",
    "gene_a_name",
    "gene_b_id",
    "gene_b_name",
    "context_model_id",
    "cell_line_name",
    "label",
    "label_status",
    "sl_evidence_rows",
    "nonsl_evidence_rows",
}


def load_search_definitions():
    source_path = ROOT / "09_tune_hyperparameters.py"
    spec = importlib.util.spec_from_file_location(
        "five_feature_search_definitions", source_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load tuning definitions from {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_split(dataset: str, split: str):
    base = CONTEXT_DATA_DIR if dataset == "contextual" else NONCONTEXT_DATA_DIR
    path = base / f"{split}.tsv"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset split not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        columns = reader.fieldnames or []
        missing = set(FEATURE_COLUMNS + ["label", "pair_id"]).difference(columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Dataset split is empty: {path}")
    if dataset == "contextual":
        sample_ids = [row["sample_id"] for row in rows]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError(f"{path.name} contains duplicate sample_id values")
    elif len({row["pair_id"] for row in rows}) != len(rows):
        raise ValueError(f"{path.name} contains duplicate gene pairs")
    try:
        features = np.asarray(
            [[float(row[column]) for column in FEATURE_COLUMNS] for row in rows],
            dtype=np.float64,
        )
        labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int32)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path.name} contains an invalid feature or label") from error
    if not np.isfinite(features).all() or set(labels) != {0, 1}:
        raise ValueError(f"{path.name} contains invalid features or labels")
    groups = np.asarray([row["pair_id"] for row in rows], dtype=object)
    return rows, features, labels, groups


def choose_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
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
    labels: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, float | int]:
    predictions = (probabilities >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(
            average_precision_score(labels, probabilities)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty results to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(
    path: Path,
    rows: list[dict[str, str]],
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> None:
    contextual = "context_model_id" in rows[0]
    id_columns = (
        [
            "sample_id",
            "pair_id",
            "gene_a_id",
            "gene_a_name",
            "gene_b_id",
            "gene_b_name",
            "context_model_id",
            "cell_line_name",
        ]
        if contextual
        else [
            "pair_id",
            "gene_a_id",
            "gene_a_name",
            "gene_b_id",
            "gene_b_name",
        ]
    )
    columns = id_columns + [
        "true_label",
        "predicted_probability_sl",
        "predicted_label",
        "threshold",
    ]
    output_rows = []
    for row, label, probability in zip(rows, labels, probabilities):
        prediction = {column: row[column] for column in id_columns}
        prediction.update(
            {
                "true_label": int(label),
                "predicted_probability_sl": f"{probability:.12g}",
                "predicted_label": int(probability >= threshold),
                "threshold": f"{threshold:.12g}",
            }
        )
        output_rows.append(prediction)
    write_tsv(path, [{column: row[column] for column in columns} for row in output_rows])


def baseline_models(dataset: str, search):
    if dataset == "noncontextual":
        xgb_parameters = {
            key: value
            for key, value in search.XGB_BASELINE.items()
            if key != "scale_pos_weight_mode"
        }
        return {
            "LogisticRegression": search.build_lr_model(
                {"C": 1.0, "class_weight": "balanced"}
            ),
            "XGBClassifier": xgb_parameters,
        }
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(random_state=42)),
            ]
        ),
        "XGBClassifier": XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device="cpu",
            n_jobs=-1,
            random_state=42,
        ),
    }


def make_baseline_xgb(parameters: dict[str, Any], labels: np.ndarray):
    negative_count = int(np.count_nonzero(labels == 0))
    positive_count = int(np.count_nonzero(labels == 1))
    return XGBClassifier(
        n_estimators=parameters["n_estimators"],
        max_depth=parameters["max_depth"],
        learning_rate=parameters["learning_rate"],
        subsample=parameters["subsample"],
        colsample_bytree=parameters["colsample_bytree"],
        min_child_weight=parameters["min_child_weight"],
        reg_lambda=parameters["reg_lambda"],
        reg_alpha=parameters["reg_alpha"],
        scale_pos_weight=negative_count / positive_count,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        device="cpu",
        n_jobs=-1,
        random_state=42,
    )


def run_baselines(dataset: str, search) -> list[dict[str, Any]]:
    train_rows, x_train, y_train, _ = read_split(dataset, "train")
    validation_rows, x_validation, y_validation, _ = read_split(dataset, "validation")
    test_rows, x_test, y_test, _ = read_split(dataset, "test")
    out_dir = OUTPUT_DIR / dataset / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    models = baseline_models(dataset, search)
    metrics_rows = []
    context_metric_rows = []
    for model_name, model_or_parameters in models.items():
        model = (
            make_baseline_xgb(model_or_parameters, y_train)
            if model_name == "XGBClassifier" and isinstance(model_or_parameters, dict)
            else model_or_parameters
        )
        model.fit(x_train, y_train)
        validation_probabilities = model.predict_proba(x_validation)[:, 1]
        threshold = choose_threshold(y_validation, validation_probabilities)
        test_probabilities = model.predict_proba(x_test)[:, 1]
        for stage, rows, labels, probabilities in (
            ("validation", validation_rows, y_validation, validation_probabilities),
            ("test", test_rows, y_test, test_probabilities),
        ):
            metrics_rows.append(
                {
                    "dataset": dataset,
                    "model": model_name,
                    "stage": stage,
                    "samples": len(rows),
                    "SL": int(np.count_nonzero(labels == 1)),
                    "NONSL": int(np.count_nonzero(labels == 0)),
                    **calculate_metrics(labels, probabilities, threshold),
                }
            )
            if dataset == "contextual":
                context_metric_rows.extend(
                    metrics_by_context(
                        model_name,
                        stage,
                        rows,
                        labels,
                        probabilities,
                        threshold,
                    )
                )
            if stage == "test":
                write_predictions(
                    out_dir / f"{model_name}_test_predictions.tsv",
                    rows,
                    labels,
                    probabilities,
                    threshold,
                )
        joblib.dump(model, out_dir / f"{model_name}_baseline.joblib")
        print(
            f"{dataset} baseline {model_name}: threshold={threshold:.4f}, "
            f"test F1={metrics_rows[-1]['f1']:.4f}",
            flush=True,
        )
    write_tsv(out_dir / "metrics.tsv", metrics_rows)
    if context_metric_rows:
        write_tsv(out_dir / "metrics_by_context.tsv", context_metric_rows)
    metadata = {
        "dataset": dataset,
        "features": FEATURE_COLUMNS,
        "training_split": f"Data/{'contextual_model_dataset' if dataset == 'contextual' else 'model_dataset_final'}/train.tsv",
        "threshold_selection_split": f"Data/{'contextual_model_dataset' if dataset == 'contextual' else 'model_dataset_final'}/validation.tsv",
        "test_split": f"Data/{'contextual_model_dataset' if dataset == 'contextual' else 'model_dataset_final'}/test.tsv",
        "baseline_policy": (
            "Non-contextual uses the project's configured LR and XGBoost baseline "
            "parameters. Contextual uses library-default LR/XGBoost parameters "
            "with the same runtime overrides as its original baseline."
        ),
        "test_caveat": (
            "The existing test split has already been used for prior project "
            "model reporting; results are exploratory rather than a pristine "
            "external estimate."
        ),
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics_rows


def run_tuned(dataset: str, search) -> list[dict[str, Any]]:
    train_rows, x_train, y_train, groups = read_split(dataset, "train")
    test_rows, x_test, y_test, test_groups = read_split(dataset, "test")
    if dataset == "contextual":
        splitter = StratifiedGroupKFold(
            n_splits=search.N_SPLITS,
            shuffle=True,
            random_state=search.CV_SEED,
        )
        folds = list(splitter.split(x_train, y_train, groups))
        for fit_indices, score_indices in folds:
            if set(groups[fit_indices]).intersection(groups[score_indices]):
                raise RuntimeError("A pair crosses contextual CV folds")
    else:
        splitter = StratifiedKFold(
            n_splits=search.N_SPLITS,
            shuffle=True,
            random_state=search.CV_SEED,
        )
        folds = list(splitter.split(x_train, y_train))

    all_results = []
    selected = {}
    candidates_by_model = {
        "LogisticRegression": list(search.LR_CANDIDATES),
        "XGBClassifier": search.make_xgb_candidates(),
    }
    for model_name, candidates in candidates_by_model.items():
        results, selection = search.evaluate_candidates(
            model_name, candidates, x_train, y_train, folds
        )
        all_results.extend(results)
        selected[model_name] = selection[model_name]

    out_dir = OUTPUT_DIR / dataset / "tuned"
    out_dir.mkdir(parents=True, exist_ok=True)
    cv_rows = []
    test_metrics_rows = []
    context_metric_rows = []
    selected_metadata = {}
    for row in all_results:
        cv_rows.append(
            {
                "model": row["model"],
                "config_id": row["config_id"],
                "threshold": row["threshold"],
                "mean_f1": row["mean_f1"],
                "std_f1": row["std_f1"],
                "fold_f1": json.dumps(row["fold_f1"]),
                "model_parameters": json.dumps(
                    row["model_parameters"], sort_keys=True
                ),
            }
        )
    write_tsv(out_dir / "cv_results.tsv", cv_rows)

    for model_name, selection in selected.items():
        parameters = selection["model_parameters"]
        if model_name == "LogisticRegression":
            model = search.build_lr_model(parameters)
            file_stem = "LogisticRegression"
        else:
            model = search.build_xgb_model(parameters, y_train)
            file_stem = "XGBClassifier"
        model.fit(x_train, y_train)
        joblib.dump(model, out_dir / f"{file_stem}_tuned.joblib")
        threshold = float(selection["threshold"])
        probabilities = model.predict_proba(x_test)[:, 1]
        metrics = calculate_metrics(y_test, probabilities, threshold)
        test_metrics_rows.append(
            {
                "dataset": dataset,
                "model": model_name,
                "stage": "test",
                "samples": len(test_rows),
                "SL": int(np.count_nonzero(y_test == 1)),
                "NONSL": int(np.count_nonzero(y_test == 0)),
                "cv_mean_f1": selection["mean_cv_f1"],
                "cv_std_f1": selection["std_cv_f1"],
                **metrics,
            }
        )
        if dataset == "contextual":
            context_metric_rows.extend(
                metrics_by_context(
                    model_name,
                    "test",
                    test_rows,
                    y_test,
                    probabilities,
                    threshold,
                )
            )
        write_predictions(
            out_dir / f"{file_stem}_tuned_test_predictions.tsv",
            test_rows,
            y_test,
            probabilities,
            threshold,
        )
        selected_metadata[model_name] = {
            **selection,
            "cv_mean_f1": selection["mean_cv_f1"],
            "cv_std_f1": selection["std_cv_f1"],
            "model_file": f"{file_stem}_tuned.joblib",
        }
        print(
            f"{dataset} tuned {model_name}: CV F1="
            f"{selection['mean_cv_f1']:.4f} +/- {selection['std_cv_f1']:.4f}, "
            f"threshold={threshold:.2f}, test F1={metrics['f1']:.4f}",
            flush=True,
        )
    write_tsv(out_dir / "test_metrics.tsv", test_metrics_rows)
    if context_metric_rows:
        write_tsv(out_dir / "test_metrics_by_context.tsv", context_metric_rows)
    metadata = {
        "dataset": dataset,
        "features": FEATURE_COLUMNS,
        "cv_method": (
            "StratifiedGroupKFold by pair_id"
            if dataset == "contextual"
            else "StratifiedKFold"
        ),
        "folds": search.N_SPLITS,
        "seed": search.CV_SEED,
        "selection_metric": "highest mean F1; lower std breaks ties",
        "thresholds": list(search.THRESHOLDS),
        "candidate_counts": {
            "LogisticRegression": len(candidates_by_model["LogisticRegression"]),
            "XGBClassifier": len(candidates_by_model["XGBClassifier"]),
        },
        "test_pair_groups_disjoint_from_train": (
            not set(groups).intersection(set(test_groups))
            if dataset == "contextual"
            else None
        ),
        "test_caveat": (
            "The test split has previously been used in project reporting and "
            "is not a pristine external holdout."
        ),
        "selected_models": selected_metadata,
        "scikit_learn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
    }
    (out_dir / "selected_parameters.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return test_metrics_rows


def main() -> None:
    search = load_search_definitions()
    all_metrics = []
    for dataset in ("noncontextual", "contextual"):
        all_metrics.extend(run_baselines(dataset, search))
        all_metrics.extend(run_tuned(dataset, search))

    summary_rows = []
    for row in all_metrics:
        if row["stage"] != "test":
            continue
        summary_rows.append(
            {
                "dataset": row["dataset"],
                "model": row["model"],
                "training_stage": (
                    "tuned" if "cv_mean_f1" in row else "baseline"
                ),
                "samples": row["samples"],
                "SL": row["SL"],
                "NONSL": row["NONSL"],
                "threshold": row["threshold"],
                "accuracy": row["accuracy"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1"],
                "cv_mean_f1": row.get("cv_mean_f1", ""),
                "cv_std_f1": row.get("cv_std_f1", ""),
            }
        )
    write_tsv(OUTPUT_DIR / "test_summary.tsv", summary_rows)
    (OUTPUT_DIR / "experiment_metadata.json").write_text(
        json.dumps(
            {
                "features": FEATURE_COLUMNS,
                "datasets": ["noncontextual", "contextual"],
                "models": ["LogisticRegression", "XGBClassifier"],
                "stages": ["baseline", "tuned"],
                "threshold_policy": (
                    "Baseline threshold selected on validation by maximum F1; "
                    "tuned threshold selected by fixed-threshold CV."
                ),
                "test_policy": (
                    "The existing test splits were evaluated after fitting and "
                    "selection; they are not untouched external holdouts."
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nFive-feature experiment complete: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
