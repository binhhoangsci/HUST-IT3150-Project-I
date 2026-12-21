import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from pair_utils import ordered_pair


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"
PROCESSED_DEPMAP_DIR = DATA_DIR / "processed_depmap"
OUTPUT_DIR = DATA_DIR / "contextual_model_dataset"
STRING_SCORE_CACHE_FILE = OUTPUT_DIR / "string_pair_scores.tsv"
SL_FILE = DATA_DIR / "Human.SL.detailed.tsv"
NONSL_FILE = DATA_DIR / "Human.non.SL.detailed.tsv"
MODEL_METADATA_FILE = PROCESSED_DEPMAP_DIR / "model_metadata_common.tsv"
CRISPR_FILE = PROCESSED_DEPMAP_DIR / "crispr_effect_common_models.tsv"
EXPRESSION_FILE = PROCESSED_DEPMAP_DIR / "expression_logp1_common_models.tsv"
STRING_LINKS_FILE = DATA_DIR / "9606.protein.links.v12.5.txt.gz"
STRING_ALIASES_FILE = DATA_DIR / "9606.protein.aliases.v12.5.txt.gz"
STRING_GENE_ID_SOURCE = "Ensembl_HGNC_entrez_id"
CURATED_CELL_LINE_ALIASES = {
    "MDA468": "MDAMB468",
}
SPLIT_SEED = 42
SPLIT_FOLDS = 20
SPLIT_TEST_FOLDS = {0, 1, 2}
SPLIT_VALIDATION_FOLDS = {3, 4, 5}
PAIR_FEATURES = [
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
]
METADATA_COLUMNS = [
    "sample_id",
    "pair_id",
    "gene_a_id",
    "gene_a_name",
    "gene_b_id",
    "gene_b_name",
    "context_model_id",
    "cell_line_name",
    "label",
    "sl_evidence_rows",
    "nonsl_evidence_rows",
]
OUTPUT_COLUMNS = [*METADATA_COLUMNS, *PAIR_FEATURES]


def read_rows(path: Path, delimiter: str = "\t"):
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file, delimiter=delimiter)


def write_tsv(path: Path, columns: list[str], rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def normalize_name(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def resolve_model_ids(name: str, aliases: dict[str, set[str]]) -> set[str]:
    normalized_name = normalize_name(name)
    direct_matches = aliases.get(normalized_name, set())
    if direct_matches:
        return direct_matches
    curated_alias = CURATED_CELL_LINE_ALIASES.get(normalized_name)
    if curated_alias:
        return aliases.get(normalize_name(curated_alias), set())
    return set()


def load_context_aliases() -> tuple[dict[str, set[str]], dict[str, dict[str, str]]]:
    aliases: dict[str, set[str]] = defaultdict(set)
    models = {}
    for row in read_rows(MODEL_METADATA_FILE):
        model_id = row["ModelID"].strip()
        if not model_id:
            raise ValueError("Blank ModelID in common DepMap metadata")
        models[model_id] = row
        for column in ("CellLineName", "StrippedCellLineName"):
            alias = normalize_name(row.get(column, "").strip())
            if alias:
                aliases[alias].add(model_id)
    if not models:
        raise ValueError(f"No common DepMap models found in {MODEL_METADATA_FILE}")
    return aliases, models


def collect_context_labels(
    aliases: dict[str, set[str]],
) -> tuple[dict[tuple[tuple[str, str], str], Counter], Counter]:
    labels: dict[tuple[tuple[str, str], str], Counter] = defaultdict(Counter)
    unmatched_contexts: Counter = Counter()
    for path, label in ((SL_FILE, 1), (NONSL_FILE, 0)):
        if not path.is_file():
            raise FileNotFoundError(f"Required label source not found: {path}")
        for row in read_rows(path):
            gene_x = (row.get("x:START_ID") or "").strip()
            gene_y = (row.get("y:END_ID") or "").strip()
            if not gene_x or not gene_y or gene_x == gene_y:
                continue
            pair = ordered_pair(gene_x, gene_y)
            for name in set(
                item.strip()
                for item in (row.get("cell_line") or "").split(";")
                if item.strip()
            ):
                model_ids = resolve_model_ids(name, aliases)
                if len(model_ids) != 1:
                    unmatched_contexts[(name, len(model_ids))] += 1
                    continue
                model_id = next(iter(model_ids))
                labels[(pair, model_id)][label] += 1
    return labels, unmatched_contexts


def read_context_profiles(
    path: Path,
    model_ids: set[str],
    gene_ids: set[str],
) -> dict[str, dict[str, float | None]]:
    profiles: dict[str, dict[str, float | None]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, delimiter="\t")
        header = next(reader, None)
        if not header or header[0] != "ModelID":
            raise ValueError(f"{path.name}: expected ModelID as first column")
        column_indices = {gene_id: index for index, gene_id in enumerate(header[1:], 1)}
        selected_indices = {
            gene_id: column_indices[gene_id]
            for gene_id in gene_ids
            if gene_id in column_indices
        }
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            model_id = row[0].strip()
            if model_id not in model_ids:
                continue
            if model_id in profiles:
                raise ValueError(f"{path.name}:{line_number}: duplicate ModelID")
            values = {}
            for gene_id, index in selected_indices.items():
                raw_value = row[index].strip() if index < len(row) else ""
                if not raw_value:
                    values[gene_id] = None
                    continue
                try:
                    value = float(raw_value)
                except ValueError as error:
                    raise ValueError(
                        f"{path.name}:{line_number}: invalid value for {gene_id}"
                    ) from error
                values[gene_id] = value if math.isfinite(value) else None
            profiles[model_id] = values
    missing_models = model_ids.difference(profiles)
    if missing_models:
        raise ValueError(
            f"{path.name} is missing {len(missing_models)} selected models"
        )
    return profiles


def map_string_proteins(
    candidate_genes: set[str],
) -> dict[str, str]:
    protein_gene_candidates: dict[str, set[str]] = defaultdict(set)
    with gzip.open(STRING_ALIASES_FILE, "rt", encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")
        required = {"#string_protein_id", "alias", "source"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"STRING aliases file is missing columns: {sorted(missing)}"
            )
        for row in reader:
            if row["source"] != STRING_GENE_ID_SOURCE:
                continue
            gene_id = row["alias"].strip()
            protein_id = row["#string_protein_id"].strip()
            if gene_id in candidate_genes and protein_id:
                protein_gene_candidates[protein_id].add(gene_id)
    return {
        protein_id: next(iter(gene_ids))
        for protein_id, gene_ids in protein_gene_candidates.items()
        if len(gene_ids) == 1
    }


def score_requested_pairs(
    requested_pairs: set[tuple[str, str]],
    protein_to_gene: dict[str, str],
) -> dict[tuple[str, str], int]:
    scores: dict[tuple[str, str], int] = {}
    with gzip.open(STRING_LINKS_FILE, "rt", encoding="utf-8") as file:
        header = next(file, "").split()
        if header != ["protein1", "protein2", "combined_score"]:
            raise ValueError(f"Unexpected STRING links header: {header}")
        for line_number, line in enumerate(file, start=2):
            fields = line.split()
            if len(fields) != 3:
                raise ValueError(f"Malformed STRING link at row {line_number}")
            protein_a, protein_b, score_text = fields
            gene_a = protein_to_gene.get(protein_a)
            gene_b = protein_to_gene.get(protein_b)
            if gene_a is None or gene_b is None or gene_a == gene_b:
                continue
            pair = ordered_pair(gene_a, gene_b)
            if pair not in requested_pairs:
                continue
            try:
                score = int(score_text)
            except ValueError as error:
                raise ValueError(
                    f"Invalid STRING combined_score at row {line_number}"
                ) from error
            if not 0 <= score <= 1000:
                raise ValueError(
                    f"STRING score outside 0-1000 at row {line_number}"
                )
            scores[pair] = max(score, scores.get(pair, 0))
    return scores


def load_or_build_string_scores(
    requested_pairs: set[tuple[str, str]],
    candidate_genes: set[str],
) -> dict[tuple[str, str], int]:
    if STRING_SCORE_CACHE_FILE.is_file():
        cached_pairs = set()
        cached_scores = {}
        for row in read_rows(STRING_SCORE_CACHE_FILE):
            pair = ordered_pair(row["gene_a_id"], row["gene_b_id"])
            cached_pairs.add(pair)
            if row["has_recorded_edge"] == "1":
                cached_scores[pair] = int(row["string_score_raw"])
        if cached_pairs == requested_pairs:
            return cached_scores

    protein_to_gene = map_string_proteins(candidate_genes)
    scores = score_requested_pairs(requested_pairs, protein_to_gene)
    write_tsv(
        STRING_SCORE_CACHE_FILE,
        [
            "gene_a_id",
            "gene_b_id",
            "string_score_raw",
            "has_recorded_edge",
        ],
        (
            {
                "gene_a_id": pair[0],
                "gene_b_id": pair[1],
                "string_score_raw": scores.get(pair, 0),
                "has_recorded_edge": int(pair in scores),
            }
            for pair in sorted(
                requested_pairs, key=lambda item: (int(item[0]), int(item[1]))
            )
        ),
    )
    return scores


def symmetric_pair_features(
    gene_a: str,
    gene_b: str,
    crispr: dict[str, dict[str, float | None]],
    expression: dict[str, dict[str, float | None]],
    model_id: str,
    string_score: float,
    string_has_recorded_edge: bool,
) -> dict[str, float] | None:
    values = {}
    for prefix, profiles in (("crispr", crispr), ("expression", expression)):
        value_a = profiles[model_id].get(gene_a)
        value_b = profiles[model_id].get(gene_b)
        if value_a is None or value_b is None:
            return None
        values[f"{prefix}_min"] = min(value_a, value_b)
        values[f"{prefix}_max"] = max(value_a, value_b)
        values[f"{prefix}_mean"] = (value_a + value_b) / 2
        values[f"{prefix}_abs_diff"] = abs(value_a - value_b)
    values["string_score"] = string_score / 1000
    values["string_has_recorded_edge"] = float(string_has_recorded_edge)
    return values


def assign_grouped_splits(
    rows: list[dict],
) -> tuple[list[dict], list[dict]]:
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int32)
    groups = np.asarray([row["pair_id"] for row in rows], dtype=object)
    splitter = StratifiedGroupKFold(
        n_splits=SPLIT_FOLDS,
        shuffle=True,
        random_state=SPLIT_SEED,
    )
    fold_ids = np.full(len(rows), -1, dtype=np.int32)
    for fold_id, (_, held_out_indices) in enumerate(
        splitter.split(np.zeros((len(rows), 1)), labels, groups)
    ):
        fold_ids[held_out_indices] = fold_id
    if np.any(fold_ids < 0):
        raise RuntimeError("Not every contextual sample received a split fold")

    split_by_fold = {
        **{fold: "test" for fold in SPLIT_TEST_FOLDS},
        **{fold: "validation" for fold in SPLIT_VALIDATION_FOLDS},
    }
    split_rows = {"train": [], "validation": [], "test": []}
    pair_splits: dict[str, str] = {}
    for row, fold_id in zip(rows, fold_ids):
        split = split_by_fold.get(int(fold_id), "train")
        row["split"] = split
        split_rows[split].append(row)
        pair_id = row["pair_id"]
        previous = pair_splits.setdefault(pair_id, split)
        if previous != split:
            raise RuntimeError(f"Pair {pair_id} crosses contextual splits")
    assignments = [
        {"pair_id": pair_id, "split": split}
        for pair_id, split in sorted(
            pair_splits.items(),
            key=lambda item: tuple(int(part) for part in item[0].split("_")),
        )
    ]
    return [*split_rows["train"], *split_rows["validation"], *split_rows["test"]], assignments


def main() -> None:
    required = [
        MODEL_METADATA_FILE,
        CRISPR_FILE,
        EXPRESSION_FILE,
        STRING_LINKS_FILE,
        STRING_ALIASES_FILE,
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    aliases, models = load_context_aliases()
    labels, unmatched_contexts = collect_context_labels(aliases)
    conflicts = {
        key: counts for key, counts in labels.items() if len(counts) > 1
    }
    resolved = {
        key: counts for key, counts in labels.items() if len(counts) == 1
    }
    if not resolved:
        raise ValueError("No unambiguous contextual labels map to DepMap")

    model_ids = {model_id for _, model_id in resolved}
    gene_ids = {gene_id for key in resolved for gene_id in key[0]}
    requested_pairs = {pair for pair, _ in resolved}
    crispr = read_context_profiles(CRISPR_FILE, model_ids, gene_ids)
    expression = read_context_profiles(EXPRESSION_FILE, model_ids, gene_ids)
    string_scores = load_or_build_string_scores(requested_pairs, gene_ids)

    gene_names: dict[str, set[str]] = defaultdict(set)
    for path in (SL_FILE, NONSL_FILE):
        for row in read_rows(path):
            gene_x = (row.get("x:START_ID") or "").strip()
            gene_y = (row.get("y:END_ID") or "").strip()
            if not gene_x or not gene_y:
                continue
            pair = ordered_pair(gene_x, gene_y)
            if pair not in requested_pairs:
                continue
            name_x = (row.get("x_name") or "").strip()
            name_y = (row.get("y_name") or "").strip()
            if gene_x == pair[0] and name_x:
                gene_names[pair[0]].add(name_x)
            if gene_x == pair[1] and name_x:
                gene_names[pair[1]].add(name_x)
            if gene_y == pair[0] and name_y:
                gene_names[pair[0]].add(name_y)
            if gene_y == pair[1] and name_y:
                gene_names[pair[1]].add(name_y)

    rows = []
    missing_features = Counter()
    for (pair, model_id), counts in resolved.items():
        gene_a, gene_b = pair
        has_string_edge = pair in string_scores
        score = string_scores.get(pair, 0)
        features = symmetric_pair_features(
            gene_a,
            gene_b,
            crispr,
            expression,
            model_id,
            score,
            has_string_edge,
        )
        if features is None:
            missing_features[next(iter(counts))] += 1
            continue
        pair_id = f"{gene_a}_{gene_b}"
        label = next(iter(counts))
        rows.append(
            {
                "sample_id": f"{pair_id}_{model_id}",
                "pair_id": pair_id,
                "gene_a_id": gene_a,
                "gene_a_name": sorted(gene_names[gene_a])[0]
                if gene_names[gene_a]
                else gene_a,
                "gene_b_id": gene_b,
                "gene_b_name": sorted(gene_names[gene_b])[0]
                if gene_names[gene_b]
                else gene_b,
                "context_model_id": model_id,
                "cell_line_name": models[model_id]["CellLineName"],
                "label": label,
                "sl_evidence_rows": counts.get(1, 0),
                "nonsl_evidence_rows": counts.get(0, 0),
                **features,
            }
        )
    if not rows:
        raise ValueError("No contextual examples have complete DepMap features")

    rows.sort(
        key=lambda row: (
            int(row["gene_a_id"]),
            int(row["gene_b_id"]),
            row["context_model_id"],
        )
    )
    split_rows, assignments = assign_grouped_splits(rows)
    for split in ("train", "validation", "test"):
        write_tsv(
            OUTPUT_DIR / f"{split}.tsv",
            [*OUTPUT_COLUMNS, "split"],
            (row for row in split_rows if row["split"] == split),
        )
    write_tsv(
        OUTPUT_DIR / "pair_split_assignments.tsv",
        ["pair_id", "split"],
        assignments,
    )

    context_tokens: Counter = Counter()
    for path in (SL_FILE, NONSL_FILE):
        for row in read_rows(path):
            label = 1 if path == SL_FILE else 0
            for name in set(
                item.strip()
                for item in (row.get("cell_line") or "").split(";")
                if item.strip()
            ):
                context_tokens[(name, label)] += 1
    mapping_rows = []
    for name in sorted(
        {context_key[0] for context_key in context_tokens},
        key=lambda item: item.casefold(),
    ):
        matched_models = aliases.get(normalize_name(name), set())
        model_id = next(iter(matched_models)) if len(matched_models) == 1 else ""
        mapping_rows.append(
            {
                "source_cell_line": name,
                "matched_model_id": model_id,
                "matched_cell_line_name": models[model_id]["CellLineName"]
                if model_id
                else "",
                "mapping_status": (
                    "unique_common_model"
                    if model_id
                    else "unmapped_or_ambiguous"
                ),
                "sl_evidence_rows": context_tokens[(name, 1)],
                "nonsl_evidence_rows": context_tokens[(name, 0)],
            }
        )
    write_tsv(
        OUTPUT_DIR / "cell_line_mapping_audit.tsv",
        [
            "source_cell_line",
            "matched_model_id",
            "matched_cell_line_name",
            "mapping_status",
            "sl_evidence_rows",
            "nonsl_evidence_rows",
        ],
        mapping_rows,
    )

    split_counts = {}
    for split in ("train", "validation", "test"):
        split_samples = [row for row in split_rows if row["split"] == split]
        split_counts[split] = {
            "samples": len(split_samples),
            "pairs": len({row["pair_id"] for row in split_samples}),
            "SL": sum(int(row["label"]) == 1 for row in split_samples),
            "NONSL": sum(int(row["label"]) == 0 for row in split_samples),
            "contexts": len(
                {row["context_model_id"] for row in split_samples}
            ),
        }
    report = {
        "label_sources": {
            "SL": str(SL_FILE.relative_to(ROOT)),
            "NONSL": str(NONSL_FILE.relative_to(ROOT)),
            "context_field": "cell_line",
            "context_policy": (
                "Split semicolon-separated cell_line annotations and retain "
                "only exact normalized matches to one common DepMap "
                "CellLineName or StrippedCellLineName."
            ),
        },
        "label_counts": {
            "pair_context_keys": len(labels),
            "conflicting_pair_contexts_dropped": len(conflicts),
            "resolved_pair_contexts_before_feature_filter": len(resolved),
            "examples_missing_contextual_features": sum(missing_features.values()),
            "examples_retained": len(rows),
            "examples_by_label": dict(Counter(int(row["label"]) for row in rows)),
            "unique_pairs_retained": len({row["pair_id"] for row in rows}),
            "unique_contexts_retained": len(
                {row["context_model_id"] for row in rows}
            ),
        },
        "unmatched_or_ambiguous_context_tokens": len(unmatched_contexts),
        "feature_policy": {
            "crispr_expression": (
                "Use the per-ModelID DepMap values, not medians across models; "
                "drop a pair-context sample if either gene is missing either "
                "value."
            ),
            "string_score": (
                "Maximum mapped STRING combined_score divided by 1000; "
                "missing links are score 0 and edge flag 0."
            ),
            "feature_columns": PAIR_FEATURES,
        },
        "split_policy": (
            "StratifiedGroupKFold with 20 folds over pair_id groups; folds "
            "0-2 test, 3-5 validation, 6-19 train. No pair_id crosses splits."
        ),
        "split_counts": split_counts,
    }
    (OUTPUT_DIR / "dataset_metadata.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "Contextual gene-pair dataset",
        "============================",
        f"Retained pair-context samples: {len(rows):,}",
        f"Unique gene pairs: {report['label_counts']['unique_pairs_retained']:,}",
        f"DepMap contexts: {report['label_counts']['unique_contexts_retained']:,}",
        (
            "Conflicting pair-context labels dropped: "
            f"{len(conflicts):,}"
        ),
        (
            "Rows dropped for missing per-context CRISPR/expression values: "
            f"{sum(missing_features.values()):,}"
        ),
        f"Unmapped or ambiguous cell-line tokens: {len(unmatched_contexts):,}",
        "",
        "Split counts:",
    ]
    for split, counts in split_counts.items():
        lines.append(
            f"{split}: samples={counts['samples']:,}, "
            f"pairs={counts['pairs']:,}, SL={counts['SL']:,}, "
            f"NONSL={counts['NONSL']:,}, contexts={counts['contexts']}"
        )
    (OUTPUT_DIR / "dataset_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))
    print(f"\nContextual dataset written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
