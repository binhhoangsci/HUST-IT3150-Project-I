from __future__ import annotations

import csv
import gzip
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.nn import functional as F

from contextual_model_utils import choose_f1_threshold


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"
NONCONTEXT_DIR = DATA_DIR / "model_dataset_final"
CONTEXT_DIR = DATA_DIR / "contextual_model_dataset"
DEPMAP_DIR = DATA_DIR / "processed_depmap"
RESULTS_DIR = DATA_DIR / "model_results" / "gnn"
SHARED_RESULTS_DIR = RESULTS_DIR / "shared"

GENE_SUMMARY_FILE = DATA_DIR / "model_dataset" / "gene_level_depmap_summary.tsv"
CRISPR_FILE = DEPMAP_DIR / "crispr_effect_common_models.tsv"
EXPRESSION_FILE = DEPMAP_DIR / "expression_logp1_common_models.tsv"
STRING_LINKS_FILE = DATA_DIR / "9606.protein.links.v12.5.txt.gz"
STRING_ALIASES_FILE = DATA_DIR / "9606.protein.aliases.v12.5.txt.gz"

SEED = 42
STRING_MIN_SCORE = 700
HIDDEN_DIM = 32
DROPOUT = 0.3
LEARNING_RATE = 0.01
WEIGHT_DECAY = 5e-4
MAX_EPOCHS = 600
EARLY_STOPPING_MIN_EPOCHS = 20
EARLY_STOPPING_PATIENCE = 25
STRING_GENE_ID_SOURCE = "Ensembl_HGNC_entrez_id"
SPLITS = ("train", "validation", "test")


class GCNLinkPredictor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = HIDDEN_DIM,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.message_layer = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = dropout
        self.pair_head = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        aggregated_features: torch.Tensor,
        adjacency: torch.Tensor,
        pair_indices: torch.Tensor,
        pair_string_features: torch.Tensor,
    ) -> torch.Tensor:
        hidden = F.relu(self.input_layer(aggregated_features))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        hidden = torch.sparse.mm(adjacency, hidden)
        hidden = F.relu(self.message_layer(hidden))
        gene_a = hidden[pair_indices[0]]
        gene_b = hidden[pair_indices[1]]
        pair_features = torch.cat(
            (
                gene_a + gene_b,
                torch.abs(gene_a - gene_b),
                gene_a * gene_b,
                pair_string_features,
            ),
            dim=1,
        )
        return self.pair_head(pair_features).squeeze(1)


def read_tsv_rows(
    path: Path,
    required_columns: tuple[str, ...],
) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file not found: {path}")
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        missing = set(required_columns).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            selected = {
                column: (row.get(column) or "").strip()
                for column in required_columns
            }
            if selected["label"] not in {"0", "1"}:
                raise ValueError(
                    f"{path.name}:{line_number}: invalid label "
                    f"{selected['label']!r}"
                )
            rows.append(selected)
    if not rows:
        raise ValueError(f"Empty split file: {path}")
    return rows


def load_splits(dataset_dir: Path, contextual: bool) -> dict[str, list[dict[str, str]]]:
    columns = [
        "pair_id",
        "gene_a_id",
        "gene_b_id",
        "label",
        "string_score",
        "string_has_recorded_edge",
        "gene_a_name",
        "gene_b_name",
    ]
    if contextual:
        columns.extend(
            ("sample_id", "context_model_id", "cell_line_name")
        )
    else:
        columns.append("label_status")
    splits = {
        name: read_tsv_rows(dataset_dir / f"{name}.tsv", tuple(columns))
        for name in SPLITS
    }
    pair_groups = {
        name: {row["pair_id"] for row in rows}
        for name, rows in splits.items()
    }
    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1 :]:
            overlap = pair_groups[left].intersection(pair_groups[right])
            if overlap:
                raise ValueError(
                    f"{dataset_dir.name}: pair_id crosses {left}/{right}: "
                    f"{next(iter(overlap))}"
                )
    return splits


def read_gene_summary() -> tuple[list[str], dict[str, str], np.ndarray]:
    path = GENE_SUMMARY_FILE
    required = (
        "entrez_id",
        "gene_name",
        "crispr_median_across_models",
        "crispr_missing_fraction",
        "expression_median_across_models",
        "expression_missing_fraction",
    )
    gene_names: dict[str, str] = {}
    values_by_gene: dict[str, list[float]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        missing = set(required).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            gene_id = (row["entrez_id"] or "").strip()
            if not gene_id or gene_id in values_by_gene:
                raise ValueError(f"{path.name}:{line_number}: invalid gene ID")
            gene_names[gene_id] = (row["gene_name"] or gene_id).strip()
            fields = (
                "crispr_median_across_models",
                "expression_median_across_models",
                "crispr_missing_fraction",
                "expression_missing_fraction",
            )
            try:
                values = [float(row[field]) for field in fields]
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{path.name}:{line_number}: invalid gene feature"
                ) from error
            values_by_gene[gene_id] = [
                value if math.isfinite(value) else float("nan")
                for value in values
            ]
    gene_ids = sorted(values_by_gene, key=int)
    values = np.asarray([values_by_gene[gene_id] for gene_id in gene_ids])
    return gene_ids, gene_names, values


def build_string_graph(
    gene_ids: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    gene_to_index = {gene_id: index for index, gene_id in enumerate(gene_ids)}
    protein_gene_candidates: dict[str, set[str]] = defaultdict(set)
    with gzip.open(STRING_ALIASES_FILE, "rt", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        required = {"#string_protein_id", "alias", "source"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"STRING aliases file is missing columns: {sorted(missing)}")
        for row in reader:
            gene_id = (row.get("alias") or "").strip()
            protein_id = (row.get("#string_protein_id") or "").strip()
            if (
                row.get("source") == STRING_GENE_ID_SOURCE
                and gene_id in gene_to_index
                and protein_id
            ):
                protein_gene_candidates[protein_id].add(gene_id)

    ambiguous_proteins = {
        protein_id
        for protein_id, candidates in protein_gene_candidates.items()
        if len(candidates) != 1
    }
    protein_to_index = {
        protein_id: gene_to_index[next(iter(candidates))]
        for protein_id, candidates in protein_gene_candidates.items()
        if len(candidates) == 1
    }
    pair_scores: dict[tuple[int, int], int] = {}
    input_links = 0
    with gzip.open(STRING_LINKS_FILE, "rt", encoding="utf-8") as file:
        header = next(file, "").split()
        if header != ["protein1", "protein2", "combined_score"]:
            raise ValueError(f"Unexpected STRING links header: {header}")
        for line_number, line in enumerate(file, start=2):
            input_links += 1
            fields = line.split()
            if len(fields) != 3:
                raise ValueError(f"Malformed STRING links row {line_number}")
            protein_a, protein_b, score_text = fields
            gene_a = protein_to_index.get(protein_a)
            gene_b = protein_to_index.get(protein_b)
            if gene_a is None or gene_b is None or gene_a == gene_b:
                continue
            try:
                score = int(score_text)
            except ValueError as error:
                raise ValueError(
                    f"Invalid STRING score at row {line_number}"
                ) from error
            if not 0 <= score <= 1000:
                raise ValueError(
                    f"STRING combined_score outside 0-1000 at row {line_number}"
                )
            if not STRING_MIN_SCORE <= score <= 1000:
                continue
            pair = (gene_a, gene_b) if gene_a < gene_b else (gene_b, gene_a)
            if score > pair_scores.get(pair, 0):
                pair_scores[pair] = score

    if not pair_scores:
        raise ValueError("No high-confidence STRING edges mapped to graph genes")
    edge_pairs = np.asarray(list(pair_scores), dtype=np.int32)
    edge_scores = np.asarray(list(pair_scores.values()), dtype=np.float32) / 1000.0
    weighted_degree = np.zeros(len(gene_ids), dtype=np.float32)
    np.add.at(weighted_degree, edge_pairs[:, 0], edge_scores)
    np.add.at(weighted_degree, edge_pairs[:, 1], edge_scores)
    metadata = {
        "source": "STRING v12.5",
        "edge_semantics": (
            "High-confidence functional association; not necessarily a "
            "direct physical interaction."
        ),
        "alias_source": STRING_GENE_ID_SOURCE,
        "input_protein_links": input_links,
        "graph_nodes": len(gene_ids),
        "mapped_proteins": len(protein_to_index),
        "ambiguous_proteins_excluded": len(ambiguous_proteins),
        "unique_undirected_gene_edges": len(edge_pairs),
        "minimum_combined_score": STRING_MIN_SCORE,
        "maximum_combined_score": 1000,
        "edge_weight": "combined_score / 1000",
        "target_SL_labels_used_as_graph_edges": False,
    }
    return edge_pairs, edge_scores, weighted_degree, metadata


def make_normalized_adjacency(
    node_count: int,
    edge_pairs: np.ndarray,
    edge_weights: np.ndarray,
) -> torch.Tensor:
    source = np.concatenate((edge_pairs[:, 0], edge_pairs[:, 1]))
    target = np.concatenate((edge_pairs[:, 1], edge_pairs[:, 0]))
    weights = np.concatenate((edge_weights, edge_weights))
    diagonal = np.arange(node_count, dtype=np.int32)
    source = np.concatenate((source, diagonal))
    target = np.concatenate((target, diagonal))
    weights = np.concatenate((weights, np.ones(node_count, dtype=np.float32)))

    indices = torch.tensor(
        np.vstack((source, target)), dtype=torch.long
    )
    values = torch.tensor(weights, dtype=torch.float32)
    adjacency = torch.sparse_coo_tensor(
        indices,
        values,
        (node_count, node_count),
        check_invariants=True,
    ).coalesce()
    indices = adjacency.indices()
    values = adjacency.values()
    degree = torch.zeros(node_count, dtype=torch.float32)
    degree.index_add_(0, indices[0], values)
    inverse_sqrt_degree = degree.clamp_min(1e-12).rsqrt()
    normalized_values = (
        values
        * inverse_sqrt_degree[indices[0]]
        * inverse_sqrt_degree[indices[1]]
    )
    return torch.sparse_coo_tensor(
        indices,
        normalized_values,
        (node_count, node_count),
        check_invariants=True,
    ).coalesce()


def standardize(
    values: np.ndarray,
    training_node_indices: np.ndarray,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    training_values = values[training_node_indices]
    means = np.nanmean(training_values, axis=0)
    if not np.isfinite(means).all():
        raise ValueError("A node feature has no finite training values")
    standard_deviations = np.nanstd(training_values, axis=0)
    standard_deviations = np.where(
        standard_deviations < 1e-8, 1.0, standard_deviations
    )
    filled = np.where(np.isfinite(values), values, means)
    scaled = (filled - means) / standard_deviations
    stats = {
        "mean": means.astype(float).tolist(),
        "standard_deviation": standard_deviations.astype(float).tolist(),
    }
    return scaled.astype(np.float32), stats


def make_noncontext_features(
    raw_features: np.ndarray,
    weighted_degree: np.ndarray,
    training_node_indices: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    log_degree = np.log1p(weighted_degree).reshape(-1, 1)
    full_features = np.column_stack((raw_features[:, :3], log_degree))
    scaled, stats = standardize(full_features, training_node_indices)
    return scaled, {
        "columns": [
            "crispr_median_across_models",
            "expression_median_across_models",
            "crispr_missing_fraction",
            "log1p_string_weighted_degree",
        ],
        "scaler": stats,
    }


def load_context_profiles(
    path: Path,
    context_ids: list[str],
    gene_ids: list[str],
) -> np.ndarray:
    context_index = {context_id: index for index, context_id in enumerate(context_ids)}
    profiles = np.full(
        (len(context_ids), len(gene_ids)),
        np.nan,
        dtype=np.float32,
    )
    seen_contexts: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, delimiter="\t")
        header = next(reader, None)
        if not header or header[0] != "ModelID":
            raise ValueError(f"{path.name}: expected ModelID as the first column")
        column_index = {gene_id: index for index, gene_id in enumerate(header[1:], 1)}
        missing_genes = set(gene_ids).difference(column_index)
        if missing_genes:
            raise ValueError(
                f"{path.name} is missing {len(missing_genes)} graph genes"
            )
        selected_columns = [column_index[gene_id] for gene_id in gene_ids]
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            context_id = row[0].strip()
            if context_id not in context_index:
                continue
            if context_id in seen_contexts:
                raise ValueError(
                    f"{path.name}:{line_number}: duplicate context {context_id}"
                )
            seen_contexts.add(context_id)
            output_row = profiles[context_index[context_id]]
            for node_index, column in enumerate(selected_columns):
                raw_value = row[column].strip() if column < len(row) else ""
                if not raw_value:
                    continue
                try:
                    value = float(raw_value)
                except ValueError as error:
                    raise ValueError(
                        f"{path.name}:{line_number}: invalid value for "
                        f"{gene_ids[node_index]}"
                    ) from error
                if math.isfinite(value):
                    output_row[node_index] = value
    missing_contexts = set(context_ids).difference(seen_contexts)
    if missing_contexts:
        raise ValueError(
            f"{path.name} is missing contexts: {sorted(missing_contexts)}"
        )
    return profiles


def make_context_features(
    crispr: np.ndarray,
    expression: np.ndarray,
    weighted_degree: np.ndarray,
    training_node_indices: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    raw_profiles = np.stack((crispr, expression), axis=-1)
    training_profiles = raw_profiles[:, training_node_indices, :]
    means = np.empty(2, dtype=np.float64)
    standard_deviations = np.empty(2, dtype=np.float64)
    for feature_index in range(2):
        observed = training_profiles[:, :, feature_index]
        observed = observed[np.isfinite(observed)]
        if not len(observed):
            raise ValueError("No training values for contextual node features")
        means[feature_index] = observed.mean()
        standard_deviations[feature_index] = observed.std()
    standard_deviations = np.where(
        standard_deviations < 1e-8, 1.0, standard_deviations
    )
    missing = ~np.isfinite(raw_profiles)
    filled = np.where(np.isfinite(raw_profiles), raw_profiles, means)
    scaled_profiles = (filled - means) / standard_deviations

    degree_raw = np.log1p(weighted_degree).reshape(-1, 1)
    scaled_degree, degree_stats = standardize(
        degree_raw, training_node_indices
    )
    degree_by_context = np.broadcast_to(
        scaled_degree[np.newaxis, :, :],
        (crispr.shape[0], crispr.shape[1], 1),
    )
    features = np.concatenate(
        (
            scaled_profiles,
            missing[:, :, :1].astype(np.float32),
            degree_by_context,
        ),
        axis=2,
    ).astype(np.float32)
    return features, {
        "columns": [
            "crispr_effect_z",
            "expression_logp1_z",
            "crispr_missing",
            "log1p_string_weighted_degree_z",
        ],
        "crispr_expression_mean": means.astype(float).tolist(),
        "crispr_expression_standard_deviation": (
            standard_deviations.astype(float).tolist()
        ),
        "degree_scaler": degree_stats,
        "missing_values": (
            "Imputed with training-node feature mean; a binary missingness "
            "indicator is retained."
        ),
    }


def encode_rows(
    rows: list[dict[str, str]],
    gene_to_index: dict[str, int],
    context_to_index: dict[str, int] | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
]:
    pairs: list[tuple[int, int]] = []
    labels: list[int] = []
    contexts: list[int] = []
    string_features: list[tuple[float, float]] = []
    for row in rows:
        gene_a = row["gene_a_id"]
        gene_b = row["gene_b_id"]
        if gene_a not in gene_to_index or gene_b not in gene_to_index:
            raise ValueError(
                f"Pair {row['pair_id']} contains a gene outside STRING graph nodes"
            )
        if gene_a == gene_b:
            raise ValueError(f"Self-pair found: {row['pair_id']}")
        pairs.append((gene_to_index[gene_a], gene_to_index[gene_b]))
        labels.append(int(row["label"]))
        try:
            pair_score = float(row["string_score"])
            has_string_edge = float(row["string_has_recorded_edge"])
        except (KeyError, ValueError) as error:
            raise ValueError(
                f"Pair {row['pair_id']} has invalid STRING pair features"
            ) from error
        if not math.isfinite(pair_score) or not math.isfinite(has_string_edge):
            raise ValueError(
                f"Pair {row['pair_id']} has non-finite STRING pair features"
            )
        string_features.append((pair_score, has_string_edge))
        if context_to_index is not None:
            context_id = row["context_model_id"]
            if context_id not in context_to_index:
                raise ValueError(f"Unknown contextual ModelID: {context_id}")
            contexts.append(context_to_index[context_id])
    pair_indices = torch.tensor(pairs, dtype=torch.long).T.contiguous()
    label_tensor = torch.tensor(labels, dtype=torch.float32)
    context_tensor = (
        torch.tensor(contexts, dtype=torch.long) if context_to_index else None
    )
    string_feature_tensor = torch.tensor(string_features, dtype=torch.float32)
    return pair_indices, label_tensor, context_tensor, string_feature_tensor


def aggregate_node_features(
    features: np.ndarray,
    adjacency: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        if features.ndim == 2:
            return torch.sparse.mm(
                adjacency, torch.tensor(features, dtype=torch.float32)
            )
        aggregated = [
            torch.sparse.mm(
                adjacency, torch.tensor(context, dtype=torch.float32)
            )
            for context in features
        ]
    return torch.stack(aggregated)


def predict_logits(
    model: GCNLinkPredictor,
    aggregated_features: torch.Tensor,
    adjacency: torch.Tensor,
    pair_indices: torch.Tensor,
    pair_string_features: torch.Tensor,
    context_indices: torch.Tensor | None,
) -> np.ndarray:
    model.eval()
    logits = torch.empty(pair_indices.shape[1], dtype=torch.float32)
    with torch.no_grad():
        if context_indices is None:
            logits[:] = model(
                aggregated_features,
                adjacency,
                pair_indices,
                pair_string_features,
            )
        else:
            for context_id in torch.unique(context_indices, sorted=True):
                positions = torch.nonzero(
                    context_indices == context_id, as_tuple=False
                ).flatten()
                logits[positions] = model(
                    aggregated_features[int(context_id)],
                    adjacency,
                    pair_indices[:, positions],
                    pair_string_features[positions],
                )
    return logits.numpy()


def classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int | None]:
    predictions = (probabilities >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()
    has_both_classes = len(np.unique(labels)) == 2
    accuracy = float(accuracy_score(labels, predictions))
    return {
        "threshold": float(threshold),
        "accuracy": accuracy,
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
            if has_both_classes
            else accuracy
        ),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn
            else 0.0
        ),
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


def contextual_metrics(
    rows: list[dict[str, str]],
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    stage: str,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[row["context_model_id"]].append(index)
    results = []
    for context_id, indices in sorted(grouped.items()):
        selected = np.asarray(indices, dtype=np.int64)
        context_labels = labels[selected]
        context_probabilities = probabilities[selected]
        results.append(
            {
                "stage": stage,
                "context_model_id": context_id,
                "cell_line_name": rows[indices[0]]["cell_line_name"],
                "samples": len(indices),
                "SL": int(np.count_nonzero(context_labels == 1)),
                "NONSL": int(np.count_nonzero(context_labels == 0)),
                "ranking_metrics_defined": len(np.unique(context_labels)) == 2,
                **classification_metrics(
                    context_labels, context_probabilities, threshold
                ),
            }
        )
    return results


def write_tsv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=columns, delimiter="\t", extrasaction="raise"
        )
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(
    path: Path,
    rows: list[dict[str, str]],
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    contextual: bool,
) -> None:
    columns = ["pair_id", "gene_a_id", "gene_a_name", "gene_b_id", "gene_b_name"]
    if contextual:
        columns.extend(("sample_id", "context_model_id", "cell_line_name"))
    else:
        columns.append("label_status")
    columns.extend(
        ("true_label", "predicted_probability_sl", "predicted_label", "threshold")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for row, label, probability in zip(rows, labels, probabilities):
            result = {column: row.get(column, "") for column in columns}
            result.update(
                {
                    "true_label": int(label),
                    "predicted_probability_sl": f"{probability:.12g}",
                    "predicted_label": int(probability >= threshold),
                    "threshold": f"{threshold:.12g}",
                }
            )
            writer.writerow(result)


def save_graph_artifacts(
    gene_ids: list[str],
    gene_names: dict[str, str],
    edge_pairs: np.ndarray,
    edge_scores: np.ndarray,
    graph_metadata: dict[str, Any],
) -> None:
    SHARED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        SHARED_RESULTS_DIR / "string_graph.npz",
        gene_ids=np.asarray(gene_ids),
        edge_pairs=edge_pairs,
        edge_scores=edge_scores,
    )
    write_tsv(
        SHARED_RESULTS_DIR / "node_index.tsv",
        [
            {
                "node_index": index,
                "entrez_id": gene_id,
                "gene_symbol": gene_names[gene_id],
            }
            for index, gene_id in enumerate(gene_ids)
        ],
        ["node_index", "entrez_id", "gene_symbol"],
    )
    (SHARED_RESULTS_DIR / "graph_metadata.json").write_text(
        json.dumps(graph_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_experiment(
    name: str,
    splits: dict[str, list[dict[str, str]]],
    gene_ids: list[str],
    gene_to_index: dict[str, int],
    adjacency: torch.Tensor,
    weighted_degree: np.ndarray,
    raw_noncontext_features: np.ndarray | None = None,
    raw_context_features: np.ndarray | None = None,
    context_ids: list[str] | None = None,
) -> dict[str, Any]:
    contextual = name == "contextual"
    train_rows = splits["train"]
    training_gene_indices = np.asarray(
        sorted(
            {
                gene_to_index[gene_id]
                for row in train_rows
                for gene_id in (row["gene_a_id"], row["gene_b_id"])
            }
        ),
        dtype=np.int64,
    )
    context_to_index = (
        {context_id: index for index, context_id in enumerate(context_ids or [])}
        if contextual
        else None
    )

    feature_metadata: dict[str, Any]
    if contextual:
        if raw_context_features is None or context_ids is None:
            raise ValueError("Contextual node profiles are required")
        crispr = raw_context_features[:, :, 0]
        expression = raw_context_features[:, :, 1]
        node_features, feature_metadata = make_context_features(
            crispr,
            expression,
            weighted_degree,
            training_gene_indices,
        )
    else:
        if raw_noncontext_features is None:
            raise ValueError("Non-contextual gene features are required")
        node_features, feature_metadata = make_noncontext_features(
            raw_noncontext_features,
            weighted_degree,
            training_gene_indices,
        )

    aggregated_features = aggregate_node_features(node_features, adjacency)
    encoded: dict[
        str,
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor,
        ],
    ] = {}
    for split_name, rows in splits.items():
        encoded[split_name] = encode_rows(
            rows, gene_to_index, context_to_index
        )
    pair_train, labels_train, contexts_train, string_train = encoded["train"]
    (
        pair_validation,
        labels_validation,
        contexts_validation,
        string_validation,
    ) = encoded["validation"]
    pair_test, labels_test, contexts_test, string_test = encoded["test"]
    positive_count = int(torch.count_nonzero(labels_train == 1))
    negative_count = int(torch.count_nonzero(labels_train == 0))
    if not positive_count or not negative_count:
        raise ValueError(f"{name} train split must contain both labels")
    positive_weight = negative_count / positive_count

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = GCNLinkPredictor(input_dim=node_features.shape[-1])
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight, dtype=torch.float32)
    )

    if contextual:
        assert contexts_train is not None
        train_context_groups = [
            torch.nonzero(contexts_train == index, as_tuple=False).flatten()
            for index in range(len(context_ids or []))
        ]
    else:
        train_context_groups = []

    history: list[dict[str, Any]] = []
    best_average_precision = -1.0
    best_validation_loss = math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        if contextual:
            total_loss = torch.zeros((), dtype=torch.float32)
            for positions in train_context_groups:
                if not len(positions):
                    continue
                context_index = int(contexts_train[positions[0]])
                logits = model(
                    aggregated_features[context_index],
                    adjacency,
                    pair_train[:, positions],
                    string_train[positions],
                )
                context_loss = loss_function(logits, labels_train[positions])
                total_loss = total_loss + (
                    context_loss * (len(positions) / len(train_rows))
                )
            training_loss = float(total_loss.detach())
            total_loss.backward()
        else:
            train_logits = model(
                aggregated_features,
                adjacency,
                pair_train,
                string_train,
            )
            loss = loss_function(train_logits, labels_train)
            training_loss = float(loss.detach())
            loss.backward()
        optimizer.step()

        validation_logits = predict_logits(
            model,
            aggregated_features,
            adjacency,
            pair_validation,
            string_validation,
            contexts_validation,
        )
        validation_probabilities = torch.sigmoid(
            torch.from_numpy(validation_logits)
        ).numpy()
        validation_loss = float(
            loss_function(
                torch.from_numpy(validation_logits),
                labels_validation,
            )
        )
        validation_average_precision = float(
            average_precision_score(
                labels_validation.numpy(), validation_probabilities
            )
        )
        improved = (
            validation_average_precision > best_average_precision + 1e-8
            or (
                abs(validation_average_precision - best_average_precision) <= 1e-8
                and validation_loss < best_validation_loss
            )
        )
        history.append(
            {
                "epoch": epoch,
                "training_loss": training_loss,
                "validation_loss": validation_loss,
                "validation_average_precision": validation_average_precision,
                "selected_checkpoint": int(improved),
            }
        )
        if improved:
            best_average_precision = validation_average_precision
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        should_stop = (
            epoch >= EARLY_STOPPING_MIN_EPOCHS
            and epochs_without_improvement >= EARLY_STOPPING_PATIENCE
        )
        if epoch == 1 or epoch % 5 == 0 or should_stop:
            print(
                f"{name} epoch {epoch}: loss={training_loss:.5f}, "
                f"val_AP={validation_average_precision:.5f}",
                flush=True,
            )
        if should_stop:
            break
    if best_state is None:
        raise RuntimeError(f"{name}: training did not produce a checkpoint")
    model.load_state_dict(best_state)

    validation_logits = predict_logits(
        model,
        aggregated_features,
        adjacency,
        pair_validation,
        string_validation,
        contexts_validation,
    )
    validation_probabilities = torch.sigmoid(
        torch.from_numpy(validation_logits)
    ).numpy()
    validation_labels_array = labels_validation.numpy()
    threshold = choose_f1_threshold(
        validation_labels_array, validation_probabilities
    )
    test_logits = predict_logits(
        model,
        aggregated_features,
        adjacency,
        pair_test,
        string_test,
        contexts_test,
    )
    test_probabilities = torch.sigmoid(torch.from_numpy(test_logits)).numpy()
    test_labels_array = labels_test.numpy()

    validation_metrics = classification_metrics(
        validation_labels_array, validation_probabilities, threshold
    )
    test_metrics = classification_metrics(
        test_labels_array, test_probabilities, threshold
    )
    output_dir = RESULTS_DIR / name / "baseline"
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    for stage, rows, labels, metrics in (
        ("validation", splits["validation"], validation_labels_array, validation_metrics),
        ("test", splits["test"], test_labels_array, test_metrics),
    ):
        metric_rows.append(
            {
                "model": "Two-layer GCN",
                "stage": stage,
                "samples": len(rows),
                "SL": int(np.count_nonzero(labels == 1)),
                "NONSL": int(np.count_nonzero(labels == 0)),
                "best_epoch": best_epoch,
                "stopping_epoch": len(history),
                **metrics,
            }
        )
    metric_columns = [
        "model",
        "stage",
        "samples",
        "SL",
        "NONSL",
        "best_epoch",
        "stopping_epoch",
        "threshold",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    write_tsv(output_dir / "metrics.tsv", metric_rows, metric_columns)
    write_tsv(
        output_dir / "training_history.tsv",
        history,
        [
            "epoch",
            "training_loss",
            "validation_loss",
            "validation_average_precision",
            "selected_checkpoint",
        ],
    )
    write_predictions(
        output_dir / "test_predictions.tsv",
        splits["test"],
        test_labels_array,
        test_probabilities,
        threshold,
        contextual,
    )
    if contextual:
        per_context_rows = contextual_metrics(
            splits["test"],
            test_labels_array,
            test_probabilities,
            threshold,
            "test",
        )
        write_tsv(
            output_dir / "test_metrics_by_context.tsv",
            per_context_rows,
            [
                "stage",
                "context_model_id",
                "cell_line_name",
                "samples",
                "SL",
                "NONSL",
                "ranking_metrics_defined",
                "threshold",
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
                "tn",
                "fp",
                "fn",
                "tp",
            ],
        )
    checkpoint_path = output_dir / "model.pt"
    torch.save(
        {
            "state_dict": best_state,
            "input_dim": int(node_features.shape[-1]),
            "hidden_dim": HIDDEN_DIM,
            "dropout": DROPOUT,
        },
        checkpoint_path,
    )
    model_metadata = {
        "model": "two-layer weighted GCN for symmetric pair classification",
        "dataset": name,
        "split_policy": (
            "Existing train/validation/test splits reused unchanged; "
            "contextual split groups by pair_id."
        ),
        "graph_metadata": "../../shared/graph_metadata.json",
        "node_index": "../../shared/node_index.tsv",
        "graph_target_label_leakage": False,
        "input_node_features": feature_metadata,
        "architecture": {
            "input_dim": int(node_features.shape[-1]),
            "hidden_dim": HIDDEN_DIM,
            "graph_convolution_layers": 2,
            "pair_readout": (
                "concat(sum, absolute difference, elementwise product, "
                "direct STRING score and recorded-edge flag)"
            ),
            "dropout": DROPOUT,
        },
        "training": {
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "positive_class_weight": positive_weight,
            "maximum_epochs": MAX_EPOCHS,
            "early_stopping_min_epochs": EARLY_STOPPING_MIN_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "early_stopping_metric": "validation average precision",
            "best_epoch": best_epoch,
            "stopping_epoch": len(history),
            "seed": SEED,
            "device": "CPU",
            "hyperparameter_search_performed": False,
        },
        "split_counts": {
            split_name: {
                "samples": len(rows),
                "SL": sum(row["label"] == "1" for row in rows),
                "NONSL": sum(row["label"] == "0" for row in rows),
                "unique_pairs": len({row["pair_id"] for row in rows}),
            }
            for split_name, rows in splits.items()
        },
        "threshold_selection": "Maximum F1 on validation, same PR-curve rule as existing baselines.",
        "threshold": threshold,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "interpretation_caveat": (
            "The STRING graph is an external input known for all splits, "
            "including a test pair's STRING edge when present; no SL/NONSL "
            "labels are inserted into the graph. The task is transductive "
            "over known gene nodes, not cold-start prediction for unseen genes. "
            "NONSL means not recorded as SL in the source, not a universal negative. "
            "The existing test split has previously been used in project reports "
            "and is not a fresh external holdout."
        ),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(model_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "dataset": name,
        "train_samples": len(splits["train"]),
        "validation_samples": len(splits["validation"]),
        "test_samples": len(splits["test"]),
        "graph_nodes": len(gene_ids),
        "graph_edges": int((adjacency._nnz() - len(gene_ids)) // 2),
        "best_epoch": best_epoch,
        "threshold": threshold,
        "validation_f1": validation_metrics["f1"],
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
    print(
        f"{name}: best_epoch={best_epoch}, threshold={threshold:.6f}, "
        f"test F1={test_metrics['f1']:.4f}, "
        f"test AP={test_metrics['average_precision']:.4f}",
        flush=True,
    )
    return summary


def main() -> None:
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SHARED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    gene_ids, gene_names, raw_noncontext_features = read_gene_summary()
    gene_to_index = {gene_id: index for index, gene_id in enumerate(gene_ids)}
    edge_pairs, edge_scores, weighted_degree, graph_metadata = build_string_graph(
        gene_ids
    )
    adjacency = make_normalized_adjacency(
        len(gene_ids), edge_pairs, edge_scores
    )
    graph_metadata["normalized_adjacency"] = (
        "Symmetric D^-1/2 (A + I) D^-1/2 with STRING score/1000 weights."
    )
    save_graph_artifacts(
        gene_ids, gene_names, edge_pairs, edge_scores, graph_metadata
    )

    noncontext_splits = load_splits(NONCONTEXT_DIR, contextual=False)
    noncontext_summary = run_experiment(
        "noncontextual",
        noncontext_splits,
        gene_ids,
        gene_to_index,
        adjacency,
        weighted_degree,
        raw_noncontext_features=raw_noncontext_features,
    )

    contextual_splits = load_splits(CONTEXT_DIR, contextual=True)
    context_ids = sorted(
        {
            row["context_model_id"]
            for rows in contextual_splits.values()
            for row in rows
        }
    )
    raw_crispr = load_context_profiles(CRISPR_FILE, context_ids, gene_ids)
    raw_expression = load_context_profiles(EXPRESSION_FILE, context_ids, gene_ids)
    raw_context_features = np.stack((raw_crispr, raw_expression), axis=-1)
    contextual_summary = run_experiment(
        "contextual",
        contextual_splits,
        gene_ids,
        gene_to_index,
        adjacency,
        weighted_degree,
        raw_context_features=raw_context_features,
        context_ids=context_ids,
    )
    summary_rows = [noncontext_summary, contextual_summary]
    write_tsv(
        RESULTS_DIR / "summary.tsv",
        summary_rows,
        list(summary_rows[0].keys()),
    )
    print(f"STRING graph nodes={len(gene_ids):,}, edges={len(edge_pairs):,}")
    print(f"GNN results written to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
