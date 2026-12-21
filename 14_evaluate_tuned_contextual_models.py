import json
from pathlib import Path

import joblib
import numpy as np

from contextual_model_utils import (
    calculate_metrics,
    metrics_by_context,
    read_split,
    write_metrics,
    write_predictions,
)


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "Data" / "model_results" / "contextual" / "hyperparameter_tuning"
SELECTED_PARAMETERS_FILE = RESULTS_DIR / "selected_parameters.json"


def main() -> None:
    if not SELECTED_PARAMETERS_FILE.is_file():
        raise FileNotFoundError(
            f"Selected contextual parameters not found: {SELECTED_PARAMETERS_FILE}"
        )
    with SELECTED_PARAMETERS_FILE.open("r", encoding="utf-8") as file:
        selected_metadata = json.load(file)
    selected_models = selected_metadata.get("selected_models")
    if not isinstance(selected_models, dict) or not selected_models:
        raise ValueError("Selected contextual model metadata is missing")

    test_rows, x_test, y_test, _ = read_split("test")
    train_rows, _, _, _ = read_split("train")
    validation_rows, _, _, _ = read_split("validation")
    train_pairs = {row["pair_id"] for row in train_rows}
    validation_pairs = {row["pair_id"] for row in validation_rows}
    test_pairs = {row["pair_id"] for row in test_rows}
    if train_pairs.intersection(test_pairs) or validation_pairs.intersection(
        test_pairs
    ):
        raise ValueError("Contextual test pairs overlap train or validation")

    overall_rows = []
    context_rows = []
    test_metrics = {}
    for model_name, information in selected_models.items():
        model_path = ROOT / information["model_file"]
        if not model_path.is_file():
            raise FileNotFoundError(f"Selected model artifact not found: {model_path}")
        model = joblib.load(model_path)
        threshold = float(information["threshold"])
        probabilities = model.predict_proba(x_test)[:, 1]
        metrics = calculate_metrics(y_test, probabilities, threshold)
        test_metrics[model_name] = metrics
        overall_rows.append(
            {
                "model": model_name,
                "threshold_from_cv": threshold,
                "samples": len(test_rows),
                "SL": int(np.count_nonzero(y_test == 1)),
                "NONSL": int(np.count_nonzero(y_test == 0)),
                **metrics,
            }
        )
        context_rows.extend(
            metrics_by_context(
                model_name,
                "test",
                test_rows,
                y_test,
                probabilities,
                threshold,
            )
        )
        safe_name = (
            "logistic_regression"
            if model_name == "LogisticRegression"
            else "xgboost"
        )
        write_predictions(
            RESULTS_DIR / f"{safe_name}_tuned_test_predictions.tsv",
            test_rows,
            y_test,
            probabilities,
            threshold,
        )
        print(
            f"{model_name}: threshold={threshold:.4f}, "
            f"accuracy={metrics['accuracy']:.4f}, "
            f"precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}, "
            f"F1={metrics['f1']:.4f}",
            flush=True,
        )

    write_metrics(RESULTS_DIR / "tuned_test_evaluation.tsv", overall_rows)
    write_metrics(
        RESULTS_DIR / "tuned_test_metrics_by_context.tsv", context_rows
    )
    metadata = {
        "evaluation": "post-tuning evaluation on contextual test split",
        "test_split": "Data/contextual_model_dataset/test.tsv",
        "test_pair_groups_disjoint_from_train": True,
        "selected_parameters_file": str(
            SELECTED_PARAMETERS_FILE.relative_to(ROOT)
        ),
        "metrics": test_metrics,
        "caveat": (
            "The contextual split is disjoint by pair_id, but source label "
            "pairs were previously used in non-contextual analyses. Treat "
            "these scores as a contextual comparison, not a fully untouched "
            "external estimate."
        ),
    }
    (RESULTS_DIR / "tuned_test_evaluation.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Test evaluation written to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
