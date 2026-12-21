import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data" / "model_dataset_final"
OUTPUT_DIR = ROOT / "Data" / "model_results" / "feature_ablation"
SPLIT_FILES = {
    "train": DATA_DIR / "train.tsv",
    "validation": DATA_DIR / "validation.tsv",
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
MODEL_PARAMETERS = {
    "C": 1.0,
    "class_weight": "balanced",
    "fit_intercept": True,
    "l1_ratio": 0.0,
    "max_iter": 5000,
    "random_state": 42,
    "solver": "lbfgs",
    "tol": 1e-4,
}
FEATURE_SETS = {
    "all_10": [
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
    ],
    "compact_6_minmax_plus_string": [
        "crispr_min",
        "crispr_max",
        "expression_min",
        "expression_max",
        "string_score",
        "string_has_recorded_edge",
    ],
    "compact_5_minmax_plus_score": [
        "crispr_min",
        "crispr_max",
        "expression_min",
        "expression_max",
        "string_score",
    ],
    "depmap_only_8": [
        "crispr_min",
        "crispr_max",
        "crispr_mean",
        "crispr_abs_diff",
        "expression_min",
        "expression_max",
        "expression_mean",
        "expression_abs_diff",
    ],
    "depmap_minmax_4": [
        "crispr_min",
        "crispr_max",
        "expression_min",
        "expression_max",
    ],
    "string_only_2": ["string_score", "string_has_recorded_edge"],
    "all_without_string_flag": [
        "crispr_min",
        "crispr_max",
        "crispr_mean",
        "crispr_abs_diff",
        "expression_min",
        "expression_max",
        "expression_mean",
        "expression_abs_diff",
        "string_score",
    ],
}


def read_split(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tập dữ liệu: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        columns = reader.fieldnames or []
        missing = METADATA_COLUMNS.difference(columns)
        if missing:
            raise ValueError(f"{path.name} thiếu cột: {sorted(missing)}")
        features = [column for column in columns if column not in METADATA_COLUMNS]
        rows = list(reader)

    if not rows:
        raise ValueError(f"{path.name} không có mẫu")

    try:
        x = np.asarray(
            [[float(row[name]) for name in features] for row in rows],
            dtype=float,
        )
        y = np.asarray([int(row["label"]) for row in rows], dtype=int)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path.name} chứa label hoặc feature không hợp lệ") from error
    if not np.isfinite(x).all():
        raise ValueError(f"{path.name} chứa feature không hữu hạn")
    if set(y) != {0, 1}:
        raise ValueError(f"{path.name} phải chứa cả hai lớp")
    return features, x, y


def best_f1_threshold(
    labels: np.ndarray, probabilities: np.ndarray
) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    if not len(thresholds):
        raise ValueError("Không thể chọn threshold từ validation")
    denominator = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    index = int(np.argmax(f1_values))
    return float(thresholds[index]), float(f1_values[index])


def main() -> None:
    train_features, x_train, y_train = read_split(SPLIT_FILES["train"])
    validation_features, x_validation, y_validation = read_split(
        SPLIT_FILES["validation"]
    )
    if train_features != validation_features:
        raise ValueError("Train và validation không có cùng thứ tự feature")

    feature_index = {name: index for index, name in enumerate(train_features)}
    for name, columns in FEATURE_SETS.items():
        missing = set(columns).difference(feature_index)
        if missing:
            raise ValueError(f"{name} tham chiếu feature không có: {sorted(missing)}")

    score_index = feature_index["string_score"]
    edge_index = feature_index["string_has_recorded_edge"]
    if np.any((x_train[:, score_index] > 0) != (x_train[:, edge_index] > 0)):
        raise ValueError("STRING edge flag không khớp với score trong train")
    if np.any(
        (x_validation[:, score_index] > 0)
        != (x_validation[:, edge_index] > 0)
    ):
        raise ValueError("STRING edge flag không khớp với score trong validation")

    results = []
    for name, columns in FEATURE_SETS.items():
        indices = [feature_index[column] for column in columns]
        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(**MODEL_PARAMETERS)),
            ]
        )
        model.fit(x_train[:, indices], y_train)
        probabilities = model.predict_proba(x_validation[:, indices])[:, 1]
        threshold, best_f1 = best_f1_threshold(y_validation, probabilities)
        predictions = (probabilities >= threshold).astype(int)
        results.append(
            {
                "feature_set": name,
                "feature_count": len(columns),
                "features": ",".join(columns),
                "validation_average_precision": average_precision_score(
                    y_validation, probabilities
                ),
                "validation_roc_auc": roc_auc_score(
                    y_validation, probabilities
                ),
                "validation_threshold_max_f1": threshold,
                "validation_precision_at_threshold": precision_score(
                    y_validation, predictions, zero_division=0
                ),
                "validation_recall_at_threshold": recall_score(
                    y_validation, predictions, zero_division=0
                ),
                "validation_f1_at_threshold": best_f1,
            }
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "validation_feature_ablation.tsv"
    columns = list(results[0])
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(results)

    for row in results:
        print(
            f"{row['feature_set']}: n={row['feature_count']}, "
            f"AP={row['validation_average_precision']:.6f}, "
            f"ROC-AUC={row['validation_roc_auc']:.6f}, "
            f"F1={row['validation_f1_at_threshold']:.6f}"
        )
    print("Test set was not read.")
    print("Results written to:", output_path)


if __name__ == "__main__":
    main()
