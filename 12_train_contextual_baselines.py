import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from contextual_model_utils import (
    FEATURE_COLUMNS,
    calculate_metrics,
    choose_f1_threshold,
    metrics_by_context,
    model_parameter_rows,
    read_split,
    write_metrics,
    write_parameter_table,
    write_predictions,
)


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "Data" / "model_results" / "contextual" / "baseline"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _, x_train, y_train, _ = read_split("train")
    validation_rows, x_validation, y_validation, _ = read_split("validation")
    test_rows, x_test, y_test, _ = read_split("test")

    models = {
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
    results = []
    context_results = []
    all_parameters = []
    for model_name, model in models.items():
        file_stem = (
            "logistic_regression" if model_name == "LogisticRegression" else "xgboost"
        )
        model.fit(x_train, y_train)
        validation_probabilities = model.predict_proba(x_validation)[:, 1]
        threshold = choose_f1_threshold(y_validation, validation_probabilities)
        test_probabilities = model.predict_proba(x_test)[:, 1]
        joblib.dump(model, RESULTS_DIR / f"{file_stem}_baseline.joblib")

        validation_metrics = calculate_metrics(
            y_validation, validation_probabilities, threshold
        )
        test_metrics = calculate_metrics(y_test, test_probabilities, threshold)
        results.extend(
            [
                {
                    "model": model_name,
                    "stage": "validation",
                    "threshold": threshold,
                    "samples": len(validation_rows),
                    "SL": int(np.count_nonzero(y_validation == 1)),
                    "NONSL": int(np.count_nonzero(y_validation == 0)),
                    **validation_metrics,
                },
                {
                    "model": model_name,
                    "stage": "test",
                    "threshold": threshold,
                    "samples": len(test_rows),
                    "SL": int(np.count_nonzero(y_test == 1)),
                    "NONSL": int(np.count_nonzero(y_test == 0)),
                    **test_metrics,
                },
            ]
        )
        context_results.extend(
            metrics_by_context(
                model_name,
                "validation",
                validation_rows,
                y_validation,
                validation_probabilities,
                threshold,
            )
        )
        context_results.extend(
            metrics_by_context(
                model_name,
                "test",
                test_rows,
                y_test,
                test_probabilities,
                threshold,
            )
        )
        write_predictions(
            RESULTS_DIR / f"{file_stem}_baseline_test_predictions.tsv",
            test_rows,
            y_test,
            test_probabilities,
            threshold,
        )
        all_parameters.extend(model_parameter_rows(model_name, model))
        print(
            f"{model_name}: threshold={threshold:.4f}, "
            f"validation F1={validation_metrics['f1']:.4f}, "
            f"test F1={test_metrics['f1']:.4f}",
            flush=True,
        )

    write_metrics(RESULTS_DIR / "baseline_metrics.tsv", results)
    write_metrics(
        RESULTS_DIR / "baseline_metrics_by_context.tsv", context_results
    )
    write_parameter_table(
        RESULTS_DIR / "baseline_parameters.tsv", all_parameters
    )
    metadata = {
        "training_split": "Data/contextual_model_dataset/train.tsv",
        "threshold_selection_split": "Data/contextual_model_dataset/validation.tsv",
        "test_split": "Data/contextual_model_dataset/test.tsv",
        "feature_columns": FEATURE_COLUMNS,
        "baseline_policy": (
            "LogisticRegression uses sklearn defaults except random_state=42; "
            "StandardScaler is fit only on train. XGBClassifier uses library "
            "defaults except objective/eval_metric, CPU histogram training, "
            "n_jobs=-1, and random_state=42."
        ),
        "test_caveat": (
            "Test is group-disjoint by gene pair in the contextual split. "
            "The same source labels were previously used for non-contextual "
            "baseline reporting, so this is not a fully untouched external set."
        ),
    }
    (RESULTS_DIR / "baseline_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Baseline artifacts written to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
