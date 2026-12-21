import csv
import json
from itertools import product
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
import xgboost
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent
TRAIN_FILE = ROOT / "Data" / "model_dataset_final" / "train.tsv"
OUTPUT_DIR = ROOT / "Data" / "model_results" / "hyperparameter_tuning"
N_SPLITS = 5
CV_SEED = 42
THRESHOLDS = tuple(round(step / 20, 2) for step in range(1, 20))
METADATA_COLUMNS = {
    "pair_id",
    "gene_a_id",
    "gene_a_name",
    "gene_b_id",
    "gene_b_name",
    "label",
    "label_status",
}

LR_CANDIDATES = tuple(
    {"C": c_value, "class_weight": class_weight}
    for c_value, class_weight in product(
        (0.01, 0.1, 1.0, 10.0, 100.0),
        (None, "balanced"),
    )
)

XGB_BASELINE = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "scale_pos_weight_mode": "train_ratio",
}
XGB_SEARCH_SPACE = {
    "n_estimators": (150, 300, 500),
    "max_depth": (2, 3, 4, 6),
    "learning_rate": (0.03, 0.05, 0.1),
    "subsample": (0.7, 0.85, 1.0),
    "colsample_bytree": (0.7, 0.85, 1.0),
    "min_child_weight": (1, 3, 5),
    "reg_lambda": (1.0, 5.0, 10.0),
    "reg_alpha": (0.0, 0.1, 1.0),
    "scale_pos_weight_mode": ("train_ratio", "1"),
}
N_XGB_RANDOM_CANDIDATES = 12


def read_training_data(
    path: Path,
) -> tuple[list[str], np.ndarray, np.ndarray, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy train set: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        columns = reader.fieldnames or []
        if "label" not in columns:
            raise ValueError(f"{path.name} thiếu cột label")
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
        raise ValueError(f"{path.name} có feature hoặc label không hợp lệ") from error

    if not np.isfinite(features).all():
        raise ValueError(f"{path.name} có feature không hữu hạn")
    if set(labels) != {0, 1}:
        raise ValueError(f"{path.name} phải có đủ hai lớp nhãn")
    return feature_columns, features, labels, len(rows)


def json_key(value: dict[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def make_xgb_candidates() -> list[dict[str, Any]]:
    candidates = [XGB_BASELINE.copy()]
    seen = {json_key(XGB_BASELINE)}
    sampled = ParameterSampler(
        XGB_SEARCH_SPACE,
        n_iter=100,
        random_state=CV_SEED,
    )
    for params in sampled:
        candidate = dict(params)
        key = json_key(candidate)
        if key in seen:
            continue
        candidates.append(candidate)
        seen.add(key)
        if len(candidates) == N_XGB_RANDOM_CANDIDATES + 1:
            break
    if len(candidates) != N_XGB_RANDOM_CANDIDATES + 1:
        raise RuntimeError("Không tạo đủ cấu hình XGBoost khác nhau")
    return candidates


def build_lr_model(params: dict[str, Any]) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=params["C"],
                    class_weight=params["class_weight"],
                    fit_intercept=True,
                    max_iter=5000,
                    random_state=CV_SEED,
                    solver="lbfgs",
                    tol=1e-4,
                ),
            ),
        ]
    )


def build_xgb_model(
    params: dict[str, Any], fit_labels: np.ndarray
) -> XGBClassifier:
    negative_count = int(np.count_nonzero(fit_labels == 0))
    positive_count = int(np.count_nonzero(fit_labels == 1))
    scale_pos_weight = (
        negative_count / positive_count
        if params["scale_pos_weight_mode"] == "train_ratio"
        else 1.0
    )
    return XGBClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        min_child_weight=params["min_child_weight"],
        reg_lambda=params["reg_lambda"],
        reg_alpha=params["reg_alpha"],
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        device="cpu",
        n_jobs=-1,
        random_state=CV_SEED,
    )


def evaluate_candidates(
    model_name: str,
    candidates: list[dict[str, Any]],
    features: np.ndarray,
    labels: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    result_rows = []
    selected_models = {}

    for candidate_index, params in enumerate(candidates, start=1):
        config_id = f"{model_name}_{candidate_index:02d}"
        fold_f1 = {threshold: [] for threshold in THRESHOLDS}
        print(
            f"{model_name}: config {candidate_index}/{len(candidates)} "
            f"({params})",
            flush=True,
        )

        for fit_indices, score_indices in folds:
            x_fit, y_fit = features[fit_indices], labels[fit_indices]
            x_score, y_score = features[score_indices], labels[score_indices]
            if model_name == "LogisticRegression":
                model = build_lr_model(params)
            else:
                model = build_xgb_model(params, y_fit)
            model.fit(x_fit, y_fit)
            probabilities = model.predict_proba(x_score)[:, 1]

            for threshold in THRESHOLDS:
                predictions = (probabilities >= threshold).astype(np.int32)
                fold_f1[threshold].append(
                    float(
                        f1_score(
                            y_score,
                            predictions,
                            zero_division=0,
                        )
                    )
                )

        for threshold, scores in fold_f1.items():
            result_rows.append(
                {
                    "model": model_name,
                    "config_id": config_id,
                    "threshold": threshold,
                    "mean_f1": float(np.mean(scores)),
                    "std_f1": float(np.std(scores, ddof=1)),
                    "fold_f1": scores,
                    "model_parameters": params,
                }
            )

    model_rows = [row for row in result_rows if row["model"] == model_name]
    ranked = sorted(
        model_rows,
        key=lambda row: (
            -row["mean_f1"],
            row["std_f1"],
            row["config_id"],
            row["threshold"],
        ),
    )
    best = ranked[0]
    selected_models[model_name] = {
        "config_id": best["config_id"],
        "model_parameters": best["model_parameters"],
        "threshold": best["threshold"],
        "mean_cv_f1": best["mean_f1"],
        "std_cv_f1": best["std_f1"],
        "fold_f1": best["fold_f1"],
        "selection_rule": (
            "Highest mean F1 over 5 fixed stratified folds; ties use lower "
            "fold standard deviation, then deterministic candidate order."
        ),
    }
    return result_rows, selected_models


def refit_selected_models(
    selected_models: dict[str, dict[str, Any]],
    features: np.ndarray,
    labels: np.ndarray,
) -> None:
    for model_name, selection in selected_models.items():
        params = selection["model_parameters"]
        if model_name == "LogisticRegression":
            model = build_lr_model(params)
            output_file = OUTPUT_DIR / "logistic_regression_selected.joblib"
        else:
            model = build_xgb_model(params, labels)
            output_file = OUTPUT_DIR / "xgboost_selected.joblib"
        model.fit(features, labels)
        joblib.dump(model, output_file)


def write_results(
    result_rows: list[dict[str, Any]],
    selected_models: dict[str, dict[str, Any]],
    feature_columns: list[str],
    sample_count: int,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_file = OUTPUT_DIR / "cv_f1_results.tsv"
    columns = [
        "model",
        "config_id",
        "threshold",
        "mean_f1",
        "std_f1",
        "fold_f1",
        "model_parameters",
    ]
    with results_file.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for row in sorted(
            result_rows,
            key=lambda item: (
                item["model"],
                -item["mean_f1"],
                item["std_f1"],
                item["config_id"],
                item["threshold"],
            ),
        ):
            writer.writerow(
                {
                    **row,
                    "fold_f1": json.dumps(row["fold_f1"]),
                    "model_parameters": json.dumps(
                        row["model_parameters"],
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                }
            )

    metadata = {
        "method": "Stratified 5-fold CV on train.tsv",
        "selection_metric": "Mean F1 across folds",
        "threshold_candidates": list(THRESHOLDS),
        "threshold_fixed_across_folds": True,
        "folds": N_SPLITS,
        "cv_random_state": CV_SEED,
        "training_file": str(TRAIN_FILE.relative_to(ROOT)),
        "validation_or_test_used_for_search": False,
        "training_samples": sample_count,
        "feature_columns": feature_columns,
        "scikit_learn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        "candidate_counts": {
            "LogisticRegression": len(LR_CANDIDATES),
            "XGBClassifier": N_XGB_RANDOM_CANDIDATES + 1,
        },
        "selected_models": selected_models,
        "caveat": (
            "The best CV score is used for model selection and may be "
            "optimistic. The existing test set was not read; it has been "
            "used in prior baseline reporting and is not a pristine holdout."
        ),
    }
    with (OUTPUT_DIR / "selected_parameters.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)


def main() -> None:
    feature_columns, features, labels, sample_count = read_training_data(
        TRAIN_FILE
    )
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=CV_SEED,
    )
    folds = list(cv.split(features, labels))
    print(
        f"Train only: {sample_count:,} pairs, {len(feature_columns)} features; "
        f"{N_SPLITS}-fold stratified CV; thresholds={THRESHOLDS}",
        flush=True,
    )

    lr_results, lr_selected = evaluate_candidates(
        "LogisticRegression",
        list(LR_CANDIDATES),
        features,
        labels,
        folds,
    )
    xgb_results, xgb_selected = evaluate_candidates(
        "XGBClassifier",
        make_xgb_candidates(),
        features,
        labels,
        folds,
    )
    selected_models = {**lr_selected, **xgb_selected}

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = lr_results + xgb_results
    write_results(
        results,
        selected_models,
        feature_columns,
        sample_count,
    )
    refit_selected_models(selected_models, features, labels)

    print("\nSelected configurations:")
    for model_name, selection in selected_models.items():
        print(
            f"{model_name}: F1={selection['mean_cv_f1']:.4f} "
            f"+/- {selection['std_cv_f1']:.4f}, "
            f"threshold={selection['threshold']:.2f}, "
            f"params={selection['model_parameters']}"
        )
    print("Results written to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
