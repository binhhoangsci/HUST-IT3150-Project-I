import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import joblib
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from contextual_model_utils import calculate_metrics, choose_f1_threshold


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data" / "model_dataset_final"
OUTPUT_DIR = ROOT / "Data" / "model_results" / "mlp_pair_baseline"
FEATURE_COLUMNS = (
    "crispr_min",
    "crispr_max",
    "expression_min",
    "expression_max",
    "string_score",
)
SEED = 42
HIDDEN_DIM = 64
DROPOUT = 0.3
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 4096
MAX_EPOCHS = 100
MIN_EPOCHS = 10
PATIENCE = 15


class PairMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(len(FEATURE_COLUMNS), HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features).squeeze(1)


def read_split(split: str):
    path = DATA_DIR / f"{split}.tsv"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset split not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        columns = reader.fieldnames or []
        missing = set(FEATURE_COLUMNS) | {"label"}
        missing -= set(columns)
        if missing:
            raise ValueError(f"{path.name} lacks columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Dataset split is empty: {path}")
    try:
        features = np.asarray(
            [[float(row[column]) for column in FEATURE_COLUMNS] for row in rows],
            dtype=np.float32,
        )
        labels = np.asarray([int(row["label"]) for row in rows], dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path.name} has an invalid feature or label") from error
    if not np.isfinite(features).all() or set(labels.astype(int)) != {0, 1}:
        raise ValueError(f"{path.name} contains invalid values or misses a class")
    return rows, torch.from_numpy(features), torch.from_numpy(labels)


def predict_probabilities(
    model: PairMLP, features: torch.Tensor, batch_size: int = 8192
) -> np.ndarray:
    model.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            logits = model(features[start : start + batch_size])
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    return np.asarray(probabilities, dtype=np.float64)


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows, x_train, y_train = read_split("train")
    validation_rows, x_validation, y_validation = read_split("validation")
    test_rows, x_test, y_test = read_split("test")
    scaler = StandardScaler()
    x_train = torch.from_numpy(scaler.fit_transform(x_train.numpy()).astype(np.float32))
    x_validation = torch.from_numpy(
        scaler.transform(x_validation.numpy()).astype(np.float32)
    )
    x_test = torch.from_numpy(scaler.transform(x_test.numpy()).astype(np.float32))

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = PairMLP()
    positive = int(torch.count_nonzero(y_train == 1))
    negative = int(torch.count_nonzero(y_train == 0))
    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negative / positive, dtype=torch.float32)
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    best_ap = -1.0
    best_epoch = 0
    stopping_epoch = MAX_EPOCHS
    best_state = None
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        permutation = torch.randperm(len(x_train))
        total_loss = 0.0
        for start in range(0, len(permutation), BATCH_SIZE):
            batch_indices = permutation[start : start + BATCH_SIZE]
            logits = model(x_train[batch_indices])
            loss = loss_function(logits, y_train[batch_indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_indices)

        validation_probabilities = predict_probabilities(model, x_validation)
        validation_ap = float(
            average_precision_score(
                y_validation.numpy().astype(np.int32),
                validation_probabilities,
            )
        )
        improved = validation_ap > best_ap + 1e-8
        history.append(
            {
                "epoch": epoch,
                "training_loss": total_loss / len(x_train),
                "validation_average_precision": validation_ap,
                "selected_checkpoint": int(improved),
            }
        )
        if improved:
            best_ap = validation_ap
            best_epoch = epoch
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        should_stop = (
            epoch >= MIN_EPOCHS and epochs_without_improvement >= PATIENCE
        )
        if epoch == 1 or epoch % 5 == 0 or should_stop:
            print(
                f"epoch={epoch} train_loss={history[-1]['training_loss']:.5f} "
                f"validation_AP={validation_ap:.5f}",
                flush=True,
            )
        if should_stop:
            stopping_epoch = epoch
            break
    if best_state is None:
        raise RuntimeError("MLP training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    validation_probabilities = predict_probabilities(model, x_validation)
    validation_labels = y_validation.numpy().astype(np.int32)
    threshold = choose_f1_threshold(validation_labels, validation_probabilities)
    test_probabilities = predict_probabilities(model, x_test)
    test_labels = y_test.numpy().astype(np.int32)

    metric_rows = []
    for stage, rows, labels, probabilities in (
        ("validation", validation_rows, validation_labels, validation_probabilities),
        ("test", test_rows, test_labels, test_probabilities),
    ):
        metric_rows.append(
            {
                "model": "Pair MLP (no graph)",
                "stage": stage,
                "samples": len(rows),
                "SL": int(np.count_nonzero(labels == 1)),
                "NONSL": int(np.count_nonzero(labels == 0)),
                "best_epoch": best_epoch,
                "stopping_epoch": stopping_epoch,
                **calculate_metrics(labels, probabilities, threshold),
            }
        )
    write_rows(OUTPUT_DIR / "metrics.tsv", metric_rows)
    write_rows(
        OUTPUT_DIR / "training_history.tsv",
        history,
    )
    write_rows(
        OUTPUT_DIR / "test_predictions.tsv",
        [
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
            for row, label, probability in zip(
                test_rows, test_labels, test_probabilities
            )
        ],
    )
    torch.save(
        {
            "state_dict": best_state,
            "input_dim": len(FEATURE_COLUMNS),
            "hidden_dim": HIDDEN_DIM,
            "dropout": DROPOUT,
        },
        OUTPUT_DIR / "model.pt",
    )
    joblib.dump(scaler, OUTPUT_DIR / "scaler.joblib")
    (OUTPUT_DIR / "metadata.json").write_text(
        json.dumps(
            {
                "model": "two-hidden-layer pair MLP without graph",
                "features": FEATURE_COLUMNS,
                "split_policy": (
                    "Existing train/validation/test pair splits reused; test "
                    "does not participate in checkpoint or threshold selection."
                ),
                "scaling": "StandardScaler fit on train only; applied unchanged to validation/test.",
                "architecture": {
                    "hidden_dimensions": [HIDDEN_DIM, HIDDEN_DIM // 2],
                    "activation": "ReLU",
                    "dropout": DROPOUT,
                },
                "training": {
                    "optimizer": "Adam",
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "batch_size": BATCH_SIZE,
                    "positive_class_weight": negative / positive,
                    "maximum_epochs": MAX_EPOCHS,
                    "minimum_epochs": MIN_EPOCHS,
                    "early_stopping_patience": PATIENCE,
                    "checkpoint_metric": "validation average precision",
                    "best_epoch": best_epoch,
                    "stopping_epoch": stopping_epoch,
                    "seed": SEED,
                },
                "threshold": threshold,
                "threshold_selection": "Maximum F1 on validation",
                "interpretation_caveat": (
                    "This MLP uses pair-level features and no graph. It is a "
                    "useful no-graph comparator, but it does not isolate only "
                    "the effect of adding STRING edges to the GCN because the "
                    "GCN uses node-level features and a different readout."
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"MLP best_epoch={best_epoch}, stopped_epoch={stopping_epoch}, "
        f"threshold={threshold:.5f}, test F1="
        f"{metric_rows[1]['f1']:.5f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
