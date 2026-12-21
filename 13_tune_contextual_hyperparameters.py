import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from contextual_model_utils import (
    model_parameter_rows,
    read_split,
    write_metrics,
    write_parameter_table,
)


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "Data" / "model_results" / "contextual" / "hyperparameter_tuning"
N_SPLITS = 5
CV_SEED = 42


def load_noncontext_search_definitions():
    source_path = ROOT / "09_tune_hyperparameters.py"
    spec = importlib.util.spec_from_file_location(
        "noncontext_hyperparameter_search", source_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load search definitions from {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) < 2:
        raise ValueError("At least two fold scores are required")
    return float(np.mean(values)), float(np.std(values, ddof=1))


def evaluate_candidate_set(
    model_name: str,
    candidates: list[dict],
    features: np.ndarray,
    labels: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    search,
) -> list[dict]:
    result_rows = []
    thresholds = search.THRESHOLDS
    for candidate_index, params in enumerate(candidates, start=1):
        config_id = f"{model_name}_{candidate_index:02d}"
        fold_metrics = {
            threshold: {
                "precision": [],
                "recall": [],
                "f1": [],
                "roc_auc": [],
                "average_precision": [],
            }
            for threshold in thresholds
        }
        print(
            f"{model_name}: config {candidate_index}/{len(candidates)} "
            f"({params})",
            flush=True,
        )
        for fit_indices, score_indices in folds:
            x_fit = features[fit_indices]
            y_fit = labels[fit_indices]
            x_score = features[score_indices]
            y_score = labels[score_indices]
            if model_name == "LogisticRegression":
                model = search.build_lr_model(params)
            else:
                model = search.build_xgb_model(params, y_fit)
            model.fit(x_fit, y_fit)
            probabilities = model.predict_proba(x_score)[:, 1]
            fold_roc_auc = float(roc_auc_score(y_score, probabilities))
            fold_average_precision = float(
                average_precision_score(y_score, probabilities)
            )
            for threshold in thresholds:
                predictions = (probabilities >= threshold).astype(np.int32)
                scores = fold_metrics[threshold]
                scores["precision"].append(
                    float(precision_score(y_score, predictions, zero_division=0))
                )
                scores["recall"].append(
                    float(recall_score(y_score, predictions, zero_division=0))
                )
                scores["f1"].append(
                    float(f1_score(y_score, predictions, zero_division=0))
                )
                scores["roc_auc"].append(fold_roc_auc)
                scores["average_precision"].append(fold_average_precision)
        for threshold, metrics in fold_metrics.items():
            precision_mean, precision_std = mean_std(metrics["precision"])
            recall_mean, recall_std = mean_std(metrics["recall"])
            f1_mean, f1_std = mean_std(metrics["f1"])
            roc_auc_mean, roc_auc_std = mean_std(metrics["roc_auc"])
            average_precision_mean, average_precision_std = mean_std(
                metrics["average_precision"]
            )
            result_rows.append(
                {
                    "model": model_name,
                    "config_id": config_id,
                    "threshold": threshold,
                    "mean_precision": precision_mean,
                    "std_precision": precision_std,
                    "fold_precision": json.dumps(metrics["precision"]),
                    "mean_recall": recall_mean,
                    "std_recall": recall_std,
                    "fold_recall": json.dumps(metrics["recall"]),
                    "mean_f1": f1_mean,
                    "std_f1": f1_std,
                    "fold_f1": json.dumps(metrics["f1"]),
                    "mean_roc_auc": roc_auc_mean,
                    "std_roc_auc": roc_auc_std,
                    "fold_roc_auc": json.dumps(metrics["roc_auc"]),
                    "mean_average_precision": average_precision_mean,
                    "std_average_precision": average_precision_std,
                    "fold_average_precision": json.dumps(
                        metrics["average_precision"]
                    ),
                    "model_parameters": json.dumps(
                        params, ensure_ascii=False, sort_keys=True
                    ),
                    "_candidate_order": candidate_index,
                }
            )
    return result_rows


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _, features, labels, groups = read_split("train")
    if len(set(groups)) < N_SPLITS:
        raise ValueError("Not enough unique gene pairs for grouped CV")
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=CV_SEED,
    )
    folds = list(splitter.split(features, labels, groups))
    for fit_indices, score_indices in folds:
        if set(groups[fit_indices]).intersection(groups[score_indices]):
            raise RuntimeError("A gene pair crosses a contextual CV fold")
        if set(labels[fit_indices]) != {0, 1} or set(labels[score_indices]) != {0, 1}:
            raise ValueError("Each contextual CV fold must contain both labels")

    search = load_noncontext_search_definitions()
    result_rows = evaluate_candidate_set(
        "LogisticRegression",
        list(search.LR_CANDIDATES),
        features,
        labels,
        folds,
        search,
    )
    result_rows.extend(
        evaluate_candidate_set(
            "XGBClassifier",
            search.make_xgb_candidates(),
            features,
            labels,
            folds,
            search,
        )
    )

    selected = {}
    for model_name in ("LogisticRegression", "XGBClassifier"):
        candidates = [
            row for row in result_rows if row["model"] == model_name
        ]
        best = min(
            candidates,
            key=lambda row: (
                -row["mean_f1"],
                row["std_f1"],
                row["_candidate_order"],
                row["threshold"],
            ),
        )
        params = json.loads(best["model_parameters"])
        if model_name == "LogisticRegression":
            model = search.build_lr_model(params)
            model_file = RESULTS_DIR / "logistic_regression_selected.joblib"
        else:
            model = search.build_xgb_model(params, labels)
            model_file = RESULTS_DIR / "xgboost_selected.joblib"
        model.fit(features, labels)
        joblib.dump(model, model_file)
        selected[model_name] = {
            "config_id": best["config_id"],
            "threshold": best["threshold"],
            "model_parameters": params,
            "cv_mean_precision": best["mean_precision"],
            "cv_std_precision": best["std_precision"],
            "cv_mean_recall": best["mean_recall"],
            "cv_std_recall": best["std_recall"],
            "cv_mean_f1": best["mean_f1"],
            "cv_std_f1": best["std_f1"],
            "cv_mean_roc_auc": best["mean_roc_auc"],
            "cv_std_roc_auc": best["std_roc_auc"],
            "cv_mean_average_precision": best["mean_average_precision"],
            "cv_std_average_precision": best["std_average_precision"],
            "model_file": str(model_file.relative_to(ROOT)),
        }
        selected[model_name]["_model"] = model

    columns = [
        "model",
        "config_id",
        "threshold",
        "mean_precision",
        "std_precision",
        "fold_precision",
        "mean_recall",
        "std_recall",
        "fold_recall",
        "mean_f1",
        "std_f1",
        "fold_f1",
        "mean_roc_auc",
        "std_roc_auc",
        "fold_roc_auc",
        "mean_average_precision",
        "std_average_precision",
        "fold_average_precision",
        "model_parameters",
    ]
    ordered_results = sorted(
        result_rows,
        key=lambda row: (
            row["model"],
            -row["mean_f1"],
            row["std_f1"],
            row["_candidate_order"],
            row["threshold"],
        ),
    )
    write_metrics(
        RESULTS_DIR / "cv_results.tsv",
        [{column: row[column] for column in columns} for row in ordered_results],
    )
    selected_rows = []
    all_parameters = []
    for model_name, information in selected.items():
        selected_rows.append(
            {
                "model": model_name,
                "config_id": information["config_id"],
                "threshold": information["threshold"],
                "cv_mean_precision": information["cv_mean_precision"],
                "cv_std_precision": information["cv_std_precision"],
                "cv_mean_recall": information["cv_mean_recall"],
                "cv_std_recall": information["cv_std_recall"],
                "cv_mean_f1": information["cv_mean_f1"],
                "cv_std_f1": information["cv_std_f1"],
                "model_parameters": json.dumps(
                    information["model_parameters"],
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
        )
        all_parameters.extend(
            model_parameter_rows(model_name, information["_model"])
        )
        print(
            f"Selected {model_name}: threshold={information['threshold']:.2f}, "
            f"CV F1={information['cv_mean_f1']:.4f} "
            f"+/- {information['cv_std_f1']:.4f}",
            flush=True,
        )
        del information["_model"]

    write_metrics(RESULTS_DIR / "selected_parameters.tsv", selected_rows)
    write_parameter_table(
        RESULTS_DIR / "selected_model_parameters.tsv", all_parameters
    )
    metadata = {
        "method": "StratifiedGroupKFold on contextual train split",
        "folds": N_SPLITS,
        "seed": CV_SEED,
        "group": "pair_id; all contexts for a pair stay in one fold",
        "selection_metric": "mean F1 across folds",
        "thresholds": list(search.THRESHOLDS),
        "validation_or_test_used_for_search": False,
        "candidate_counts": {
            "LogisticRegression": len(search.LR_CANDIDATES),
            "XGBClassifier": len(search.make_xgb_candidates()),
        },
        "selected_models": selected,
        "test_caveat": (
            "The contextual split is disjoint by pair_id, but source label "
            "pairs were previously used in non-contextual analyses."
        ),
    }
    (RESULTS_DIR / "selected_parameters.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"CV candidate results written to: {RESULTS_DIR / 'cv_results.tsv'}")


if __name__ == "__main__":
    main()
