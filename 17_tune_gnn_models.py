from __future__ import annotations

import csv
import importlib.util
import json
import random
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch import nn


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "Data" / "model_results" / "gnn"
N_SPLITS = 5
CV_SEED = 42
MAX_EPOCHS = 600
EARLY_STOPPING_MIN_EPOCHS = 20
EARLY_STOPPING_PATIENCE = 25
THRESHOLDS = tuple(round(step / 20, 2) for step in range(1, 20))
SEARCH_CANDIDATES = (
    {
        "hidden_dim": 32,
        "dropout": 0.3,
        "learning_rate": 0.01,
        "weight_decay": 5e-4,
    },
    {
        "hidden_dim": 16,
        "dropout": 0.3,
        "learning_rate": 0.01,
        "weight_decay": 5e-4,
    },
    {
        "hidden_dim": 64,
        "dropout": 0.3,
        "learning_rate": 0.01,
        "weight_decay": 5e-4,
    },
    {
        "hidden_dim": 32,
        "dropout": 0.5,
        "learning_rate": 0.01,
        "weight_decay": 5e-4,
    },
    {
        "hidden_dim": 32,
        "dropout": 0.3,
        "learning_rate": 0.003,
        "weight_decay": 5e-4,
    },
)


def load_runner():
    path = ROOT / "16_run_gnn_models.py"
    spec = importlib.util.spec_from_file_location("gnn_runner_for_tuning", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load GNN runner from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_rows(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=columns, delimiter="\t", extrasaction="raise"
        )
        writer.writeheader()
        writer.writerows(rows)


def make_folds(
    name: str,
    train_rows: list[dict[str, str]],
) -> list[tuple[np.ndarray, np.ndarray]]:
    labels = np.asarray([int(row["label"]) for row in train_rows], dtype=np.int32)
    indices = np.arange(len(train_rows))
    if name == "contextual":
        groups = np.asarray([row["pair_id"] for row in train_rows], dtype=object)
        splitter = StratifiedGroupKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=CV_SEED,
        )
        folds = list(splitter.split(indices, labels, groups))
        for fit_indices, score_indices in folds:
            if set(groups[fit_indices]).intersection(groups[score_indices]):
                raise RuntimeError("A pair crosses a contextual GNN CV fold")
    else:
        pair_ids = [row["pair_id"] for row in train_rows]
        if len(pair_ids) != len(set(pair_ids)):
            raise ValueError("Non-contextual train rows must have unique pair_id values")
        splitter = StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=CV_SEED,
        )
        folds = list(splitter.split(indices, labels))
    for fit_indices, score_indices in folds:
        if set(labels[fit_indices]) != {0, 1} or set(labels[score_indices]) != {0, 1}:
            raise ValueError(f"{name} CV fold does not contain both classes")
    return folds


def prepare_fold(
    runner,
    train_rows: list[dict[str, str]],
    score_rows: list[dict[str, str]],
    name: str,
    gene_ids: list[str],
    gene_to_index: dict[str, int],
    adjacency: torch.Tensor,
    weighted_degree: np.ndarray,
    raw_noncontext_features: np.ndarray | None,
    raw_context_features: np.ndarray | None,
    context_ids: list[str],
):
    contextual = name == "contextual"
    train_gene_indices = np.asarray(
        sorted(
            {
                gene_to_index[row[column]]
                for row in train_rows
                for column in ("gene_a_id", "gene_b_id")
            }
        ),
        dtype=np.int64,
    )
    context_to_index = (
        {context_id: index for index, context_id in enumerate(context_ids)}
        if contextual
        else None
    )
    if contextual:
        if raw_context_features is None:
            raise ValueError("Missing contextual GNN node features")
        node_features, feature_metadata = runner.make_context_features(
            raw_context_features[:, :, 0],
            raw_context_features[:, :, 1],
            weighted_degree,
            train_gene_indices,
        )
    else:
        if raw_noncontext_features is None:
            raise ValueError("Missing non-contextual GNN node features")
        node_features, feature_metadata = runner.make_noncontext_features(
            raw_noncontext_features,
            weighted_degree,
            train_gene_indices,
        )
    aggregated = runner.aggregate_node_features(node_features, adjacency)
    (
        train_pairs,
        train_labels,
        train_contexts,
        train_string_features,
    ) = runner.encode_rows(
        train_rows, gene_to_index, context_to_index
    )
    (
        score_pairs,
        score_labels,
        score_contexts,
        score_string_features,
    ) = runner.encode_rows(
        score_rows, gene_to_index, context_to_index
    )
    return (
        node_features,
        feature_metadata,
        aggregated,
        train_pairs,
        train_labels,
        train_contexts,
        train_string_features,
        score_pairs,
        score_labels,
        score_contexts,
        score_string_features,
    )


def fit_fold(
    runner,
    name: str,
    params: dict[str, Any],
    fold_index: int,
    train_rows: list[dict[str, str]],
    score_rows: list[dict[str, str]],
    gene_ids: list[str],
    gene_to_index: dict[str, int],
    adjacency: torch.Tensor,
    weighted_degree: np.ndarray,
    raw_noncontext_features: np.ndarray | None,
    raw_context_features: np.ndarray | None,
    context_ids: list[str],
    max_epochs: int = MAX_EPOCHS,
    min_epochs: int = EARLY_STOPPING_MIN_EPOCHS,
    patience: int = EARLY_STOPPING_PATIENCE,
):
    (
        node_features,
        _,
        aggregated,
        train_pairs,
        train_labels,
        train_contexts,
        train_string_features,
        score_pairs,
        score_labels,
        score_contexts,
        score_string_features,
    ) = prepare_fold(
        runner,
        train_rows,
        score_rows,
        name,
        gene_ids,
        gene_to_index,
        adjacency,
        weighted_degree,
        raw_noncontext_features,
        raw_context_features,
        context_ids,
    )
    seed = CV_SEED + fold_index
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = runner.GCNLinkPredictor(
        input_dim=int(node_features.shape[-1]),
        hidden_dim=params["hidden_dim"],
        dropout=params["dropout"],
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params["learning_rate"],
        weight_decay=params["weight_decay"],
    )
    positive = int(torch.count_nonzero(train_labels == 1))
    negative = int(torch.count_nonzero(train_labels == 0))
    if not positive or not negative:
        raise ValueError("A GNN training fold must contain both classes")
    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negative / positive, dtype=torch.float32)
    )
    if name == "contextual":
        if train_contexts is None:
            raise RuntimeError("Contextual training rows have no context indices")
        train_context_groups = [
            torch.nonzero(train_contexts == index, as_tuple=False).flatten()
            for index in range(len(context_ids))
        ]
    else:
        train_context_groups = []

    best_ap = -1.0
    best_loss = float("inf")
    best_epoch = 0
    stopping_epoch = max_epochs
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        if name == "contextual":
            total_loss = torch.zeros((), dtype=torch.float32)
            for positions in train_context_groups:
                if not len(positions):
                    continue
                context_index = int(train_contexts[positions[0]])
                logits = model(
                    aggregated[context_index],
                    adjacency,
                    train_pairs[:, positions],
                    train_string_features[positions],
                )
                total_loss = total_loss + loss_function(
                    logits, train_labels[positions]
                ) * (len(positions) / len(train_rows))
            loss = total_loss
        else:
            logits = model(
                aggregated,
                adjacency,
                train_pairs,
                train_string_features,
            )
            loss = loss_function(logits, train_labels)
        loss.backward()
        optimizer.step()

        validation_logits = runner.predict_logits(
            model,
            aggregated,
            adjacency,
            score_pairs,
            score_string_features,
            score_contexts,
        )
        probabilities = torch.sigmoid(
            torch.from_numpy(validation_logits)
        ).numpy()
        score_labels_array = score_labels.numpy()
        average_precision = float(
            average_precision_score(score_labels_array, probabilities)
        )
        validation_loss = float(
            loss_function(
                torch.from_numpy(validation_logits),
                score_labels,
            )
        )
        improved = (
            average_precision > best_ap + 1e-8
            or (
                abs(average_precision - best_ap) <= 1e-8
                and validation_loss < best_loss
            )
        )
        if improved:
            best_ap = average_precision
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epoch >= min_epochs and epochs_without_improvement >= patience:
            stopping_epoch = epoch
            break
    if best_state is None:
        raise RuntimeError(f"{name} fold {fold_index}: no checkpoint selected")
    model.load_state_dict(best_state)
    score_logits = runner.predict_logits(
        model,
        aggregated,
        adjacency,
        score_pairs,
        score_string_features,
        score_contexts,
    )
    score_probabilities = torch.sigmoid(torch.from_numpy(score_logits)).numpy()
    return (
        score_labels.numpy(),
        score_probabilities,
        best_epoch,
        stopping_epoch,
        best_ap,
    )


def train_full(
    runner,
    name: str,
    params: dict[str, Any],
    epochs: int,
    splits: dict[str, list[dict[str, str]]],
    gene_ids: list[str],
    gene_names: dict[str, str],
    gene_to_index: dict[str, int],
    adjacency: torch.Tensor,
    weighted_degree: np.ndarray,
    raw_noncontext_features: np.ndarray | None,
    raw_context_features: np.ndarray | None,
    context_ids: list[str],
    threshold: float,
    cv_summary: dict[str, Any],
) -> dict[str, Any]:
    train_rows = splits["train"]
    test_rows = splits["test"]
    node_features, feature_metadata, aggregated = None, None, None
    train_gene_indices = np.asarray(
        sorted(
            {
                gene_to_index[row[column]]
                for row in train_rows
                for column in ("gene_a_id", "gene_b_id")
            }
        ),
        dtype=np.int64,
    )
    contextual = name == "contextual"
    context_to_index = (
        {context_id: index for index, context_id in enumerate(context_ids)}
        if contextual
        else None
    )
    if contextual:
        if raw_context_features is None:
            raise ValueError("Missing contextual GNN node features")
        node_features, feature_metadata = runner.make_context_features(
            raw_context_features[:, :, 0],
            raw_context_features[:, :, 1],
            weighted_degree,
            train_gene_indices,
        )
    else:
        if raw_noncontext_features is None:
            raise ValueError("Missing non-contextual GNN node features")
        node_features, feature_metadata = runner.make_noncontext_features(
            raw_noncontext_features,
            weighted_degree,
            train_gene_indices,
        )
    aggregated = runner.aggregate_node_features(node_features, adjacency)
    (
        train_pairs,
        train_labels,
        train_contexts,
        train_string_features,
    ) = runner.encode_rows(
        train_rows, gene_to_index, context_to_index
    )
    (
        test_pairs,
        test_labels,
        test_contexts,
        test_string_features,
    ) = runner.encode_rows(
        test_rows, gene_to_index, context_to_index
    )

    random.seed(CV_SEED)
    np.random.seed(CV_SEED)
    torch.manual_seed(CV_SEED)
    model = runner.GCNLinkPredictor(
        input_dim=int(node_features.shape[-1]),
        hidden_dim=params["hidden_dim"],
        dropout=params["dropout"],
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params["learning_rate"],
        weight_decay=params["weight_decay"],
    )
    positive = int(torch.count_nonzero(train_labels == 1))
    negative = int(torch.count_nonzero(train_labels == 0))
    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negative / positive, dtype=torch.float32)
    )
    if contextual:
        if train_contexts is None:
            raise RuntimeError("Contextual training rows have no context indices")
        train_context_groups = [
            torch.nonzero(train_contexts == index, as_tuple=False).flatten()
            for index in range(len(context_ids))
        ]
    else:
        train_context_groups = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        if contextual:
            total_loss = torch.zeros((), dtype=torch.float32)
            for positions in train_context_groups:
                if not len(positions):
                    continue
                context_index = int(train_contexts[positions[0]])
                logits = model(
                    aggregated[context_index],
                    adjacency,
                    train_pairs[:, positions],
                    train_string_features[positions],
                )
                total_loss = total_loss + loss_function(
                    logits, train_labels[positions]
                ) * (len(positions) / len(train_rows))
            loss = total_loss
        else:
            loss = loss_function(
                model(
                    aggregated,
                    adjacency,
                    train_pairs,
                    train_string_features,
                ),
                train_labels,
            )
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"{name} tuned refit epoch {epoch}/{epochs}",
                flush=True,
            )

    test_logits = runner.predict_logits(
        model,
        aggregated,
        adjacency,
        test_pairs,
        test_string_features,
        test_contexts,
    )
    test_probabilities = torch.sigmoid(torch.from_numpy(test_logits)).numpy()
    labels = test_labels.numpy()
    test_metrics = runner.classification_metrics(labels, test_probabilities, threshold)
    validation_metrics = {
        "mean_cv_f1": cv_summary["mean_f1"],
        "std_cv_f1": cv_summary["std_f1"],
        "threshold": threshold,
    }

    output_dir = RESULTS_DIR / name / "tuned"
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_row = {
        "model": "Two-layer GCN",
        "stage": "test",
        "samples": len(test_rows),
        "SL": int(np.count_nonzero(labels == 1)),
        "NONSL": int(np.count_nonzero(labels == 0)),
        "best_epoch": epochs,
        "stopping_epoch": epochs,
        **test_metrics,
    }
    columns = [
        "model", "stage", "samples", "SL", "NONSL", "best_epoch",
        "stopping_epoch", "threshold", "accuracy", "balanced_accuracy",
        "precision", "recall", "f1", "roc_auc", "average_precision", "tn",
        "fp", "fn", "tp",
    ]
    write_rows(output_dir / "metrics.tsv", [metric_row], columns)
    runner.write_predictions(
        output_dir / "test_predictions.tsv",
        test_rows,
        labels,
        test_probabilities,
        threshold,
        contextual,
    )
    if contextual:
        rows_by_context = runner.contextual_metrics(
            test_rows, labels, test_probabilities, threshold, "test"
        )
        write_rows(
            output_dir / "test_metrics_by_context.tsv",
            rows_by_context,
            [
                "stage", "context_model_id", "cell_line_name", "samples", "SL",
                "NONSL", "threshold", "accuracy", "precision", "recall", "f1",
                "ranking_metrics_defined", "balanced_accuracy", "roc_auc",
                "average_precision", "tn", "fp", "fn", "tp",
            ],
        )
    checkpoint_path = output_dir / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": int(node_features.shape[-1]),
            "hidden_dim": params["hidden_dim"],
            "dropout": params["dropout"],
        },
        checkpoint_path,
    )
    metadata = {
        "model": "two-layer weighted GCN for symmetric pair classification",
        "dataset": name,
        "feature_representation": (
            "4 graph node features; direct pair-level STRING score and edge "
            "flag are appended to the pair readout."
        ),
        "split_policy": (
            "Five-fold CV within existing train only; contextual folds are "
            "grouped by pair_id. Existing validation and test were not used "
            "to choose hyperparameters."
        ),
        "architecture": {
            "input_dim": int(node_features.shape[-1]),
            "hidden_dim": params["hidden_dim"],
            "graph_convolution_layers": 2,
            "pair_readout": (
                "concat(sum, absolute difference, elementwise product, "
                "direct STRING score and recorded-edge flag)"
            ),
            "dropout": params["dropout"],
        },
        "training": {
            "optimizer": "Adam",
            "learning_rate": params["learning_rate"],
            "weight_decay": params["weight_decay"],
            "positive_class_weight": negative / positive,
            "refit_epochs": epochs,
            "refit_epochs_policy": "Median best epoch across the 5 CV folds.",
            "seed": CV_SEED,
            "device": "CPU",
            "hyperparameter_search_performed": True,
            "cv_folds": N_SPLITS,
            "cv_threshold_candidates": list(THRESHOLDS),
            "selected_cv_mean_f1": cv_summary["mean_f1"],
            "selected_cv_std_f1": cv_summary["std_f1"],
            "selected_fold_best_epochs": cv_summary["fold_best_epochs"],
            "selected_fold_stopping_epochs": (
                cv_summary["fold_stopping_epochs"]
            ),
            "early_stopping_min_epochs": EARLY_STOPPING_MIN_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        },
        "input_node_features": feature_metadata,
        "threshold_selection": (
            "Selected jointly with hyperparameters by maximum mean F1 over "
            "the fixed 5-fold CV threshold grid."
        ),
        "threshold": threshold,
        "test_metrics": test_metrics,
        "interpretation_caveat": (
            "Transductive STRING graph includes known graph edges and node "
            "features for test genes but no target labels. The existing test "
            "split has been used in prior reports and is not an untouched "
            "external holdout. NONSL means not recorded as SL in the source."
        ),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "dataset": name,
        "model_stage": "tuned",
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "graph_nodes": len(gene_ids),
        "graph_edges": int((adjacency._nnz() - len(gene_ids)) // 2),
        "best_epoch": epochs,
        "threshold": threshold,
        "cv_mean_f1": cv_summary["mean_f1"],
        "cv_std_f1": cv_summary["std_f1"],
        "test_accuracy": test_metrics["accuracy"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1": test_metrics["f1"],
        "test_roc_auc": test_metrics["roc_auc"],
        "test_average_precision": test_metrics["average_precision"],
        "test_tn": test_metrics["tn"],
        "test_fp": test_metrics["fp"],
        "test_fn": test_metrics["fn"],
        "test_tp": test_metrics["tp"],
        "output_directory": str(output_dir.relative_to(ROOT)),
    }
    return summary


def tune_dataset(
    runner,
    name: str,
    splits: dict[str, list[dict[str, str]]],
    gene_ids: list[str],
    gene_names: dict[str, str],
    gene_to_index: dict[str, int],
    adjacency: torch.Tensor,
    weighted_degree: np.ndarray,
    raw_noncontext_features: np.ndarray | None,
    raw_context_features: np.ndarray | None,
    context_ids: list[str],
) -> dict[str, Any]:
    folds = make_folds(name, splits["train"])
    output_dir = RESULTS_DIR / name / "tuned"
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_results: list[dict[str, Any]] = []
    fold_results: list[dict[str, Any]] = []
    for candidate_index, params in enumerate(SEARCH_CANDIDATES, start=1):
        config_id = f"gcn_{candidate_index:02d}"
        fold_probabilities: list[np.ndarray] = []
        fold_labels: list[np.ndarray] = []
        fold_epochs: list[int] = []
        fold_stopping_epochs: list[int] = []
        fold_average_precision: list[float] = []
        print(
            f"{name}: tuning {config_id}/{len(SEARCH_CANDIDATES)} {params}",
            flush=True,
        )
        for fold_index, (fit_indices, score_indices) in enumerate(folds):
            train_rows = [splits["train"][int(index)] for index in fit_indices]
            score_rows = [splits["train"][int(index)] for index in score_indices]
            (
                labels,
                probabilities,
                best_epoch,
                stopping_epoch,
                average_precision,
            ) = fit_fold(
                runner,
                name,
                params,
                fold_index,
                train_rows,
                score_rows,
                gene_ids,
                gene_to_index,
                adjacency,
                weighted_degree,
                raw_noncontext_features,
                raw_context_features,
                context_ids,
            )
            fold_labels.append(labels)
            fold_probabilities.append(probabilities)
            fold_epochs.append(best_epoch)
            fold_stopping_epochs.append(stopping_epoch)
            fold_average_precision.append(average_precision)
            fold_results.append(
                {
                    "config_id": config_id,
                    "fold": fold_index + 1,
                    "fit_samples": len(train_rows),
                    "score_samples": len(score_rows),
                    "best_epoch": best_epoch,
                    "stopping_epoch": stopping_epoch,
                    "average_precision": average_precision,
                    "parameters": json.dumps(params, sort_keys=True),
                }
            )
            print(
                f"{name} {config_id} fold {fold_index + 1}/{N_SPLITS}: "
                f"best_epoch={best_epoch}, stopped_epoch={stopping_epoch}, "
                f"AP={average_precision:.5f}",
                flush=True,
            )

        fold_f1_by_threshold: dict[float, list[float]] = {
            threshold: [] for threshold in THRESHOLDS
        }
        for labels, probabilities in zip(fold_labels, fold_probabilities):
            for threshold in THRESHOLDS:
                predictions = (probabilities >= threshold).astype(np.int32)
                fold_f1_by_threshold[threshold].append(
                    float(f1_score(labels, predictions, zero_division=0))
                )
        for threshold, values in fold_f1_by_threshold.items():
            candidate_results.append(
                {
                    "config_id": config_id,
                    "candidate_order": candidate_index,
                    "threshold": threshold,
                    "mean_f1": float(np.mean(values)),
                    "std_f1": float(np.std(values, ddof=1)),
                    "fold_f1": json.dumps(values),
                    "mean_average_precision": float(np.mean(fold_average_precision)),
                    "std_average_precision": float(
                        np.std(fold_average_precision, ddof=1)
                    ),
                    "fold_average_precision": json.dumps(fold_average_precision),
                    "fold_best_epochs": json.dumps(fold_epochs),
                    "fold_stopping_epochs": json.dumps(fold_stopping_epochs),
                    "parameters": json.dumps(params, sort_keys=True),
                }
            )
        write_rows(
            output_dir / "fold_metrics.tsv",
            fold_results,
            [
                "config_id", "fold", "fit_samples", "score_samples",
                "best_epoch", "stopping_epoch", "average_precision",
                "parameters",
            ],
        )
        write_rows(
            output_dir / "cv_results.tsv",
            candidate_results,
            [
                "config_id", "candidate_order", "threshold", "mean_f1",
                "std_f1", "fold_f1", "mean_average_precision",
                "std_average_precision", "fold_average_precision",
                "fold_best_epochs", "fold_stopping_epochs", "parameters",
            ],
        )

    best = min(
        candidate_results,
        key=lambda row: (
            -row["mean_f1"],
            row["std_f1"],
            row["candidate_order"],
            row["threshold"],
        ),
    )
    params = json.loads(best["parameters"])
    fold_epochs = json.loads(best["fold_best_epochs"])
    fold_stopping_epochs = json.loads(best["fold_stopping_epochs"])
    refit_epochs = max(1, int(median(fold_epochs)))
    cv_summary = {
        "config_id": best["config_id"],
        "parameters": params,
        "threshold": best["threshold"],
        "mean_f1": best["mean_f1"],
        "std_f1": best["std_f1"],
        "mean_average_precision": best["mean_average_precision"],
        "std_average_precision": best["std_average_precision"],
        "fold_best_epochs": fold_epochs,
        "fold_stopping_epochs": fold_stopping_epochs,
        "refit_epochs": refit_epochs,
        "selection_rule": (
            "Highest mean F1 over 5 fixed folds and 19 fixed thresholds; "
            "ties use lower fold standard deviation, then candidate order."
        ),
    }
    (output_dir / "selected_parameters.json").write_text(
        json.dumps(
            {
                "dataset": name,
                "folds": N_SPLITS,
                "cv_seed": CV_SEED,
                "search_candidates": SEARCH_CANDIDATES,
                "threshold_candidates": THRESHOLDS,
                "validation_and_test_used_for_search": False,
                "selected": cv_summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"{name}: selected {best['config_id']} threshold={best['threshold']:.2f} "
        f"CV F1={best['mean_f1']:.4f} +/- {best['std_f1']:.4f}; "
        f"refit_epochs={refit_epochs}",
        flush=True,
    )
    return train_full(
        runner,
        name,
        params,
        refit_epochs,
        splits,
        gene_ids,
        gene_names,
        gene_to_index,
        adjacency,
        weighted_degree,
        raw_noncontext_features,
        raw_context_features,
        context_ids,
        float(best["threshold"]),
        cv_summary,
    )


def main() -> None:
    runner = load_runner()
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    gene_ids, gene_names, raw_noncontext_features = runner.read_gene_summary()
    gene_to_index = {gene_id: index for index, gene_id in enumerate(gene_ids)}
    edge_pairs, edge_scores, weighted_degree, _ = runner.build_string_graph(gene_ids)
    adjacency = runner.make_normalized_adjacency(
        len(gene_ids), edge_pairs, edge_scores
    )

    noncontext_splits = runner.load_splits(
        runner.NONCONTEXT_DIR, contextual=False
    )
    noncontext_summary = tune_dataset(
        runner,
        "noncontextual",
        noncontext_splits,
        gene_ids,
        gene_names,
        gene_to_index,
        adjacency,
        weighted_degree,
        raw_noncontext_features,
        None,
        [],
    )

    contextual_splits = runner.load_splits(runner.CONTEXT_DIR, contextual=True)
    context_ids = sorted(
        {
            row["context_model_id"]
            for rows in contextual_splits.values()
            for row in rows
        }
    )
    raw_crispr = runner.load_context_profiles(
        runner.CRISPR_FILE, context_ids, gene_ids
    )
    raw_expression = runner.load_context_profiles(
        runner.EXPRESSION_FILE, context_ids, gene_ids
    )
    raw_context_features = np.stack((raw_crispr, raw_expression), axis=-1)
    contextual_summary = tune_dataset(
        runner,
        "contextual",
        contextual_splits,
        gene_ids,
        gene_names,
        gene_to_index,
        adjacency,
        weighted_degree,
        None,
        raw_context_features,
        context_ids,
    )
    summaries = [noncontext_summary, contextual_summary]
    write_rows(
        RESULTS_DIR / "tuned_summary.tsv",
        summaries,
        list(summaries[0].keys()),
    )
    print(f"Tuned GNN results written to: {RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
