import csv
from collections import Counter, defaultdict
from pathlib import Path
import re

from pair_utils import ordered_pair


ROOT = Path(__file__).resolve().parent
LABELS_FILE = ROOT / "Data" / "processed_labels" / "pair_summary_all.tsv"
NONCONTEXT_FEATURES_FILE = ROOT / "Data" / "model_dataset_final" / "test.tsv"
NONCONTEXT_PREDICTIONS_FILE = (
    ROOT
    / "Data"
    / "model_results"
    / "five_feature_models"
    / "noncontextual"
    / "tuned"
    / "XGBClassifier_tuned_test_predictions.tsv"
)
CONTEXT_FEATURES_FILE = ROOT / "Data" / "contextual_model_dataset" / "test.tsv"
CONTEXT_PREDICTIONS_FILE = (
    ROOT
    / "Data"
    / "model_results"
    / "five_feature_models"
    / "contextual"
    / "tuned"
    / "XGBClassifier_tuned_test_predictions.tsv"
)
DEGREE_FILE = ROOT / "Data" / "sl_analysis" / "string_gene_degree_centrality.tsv"
OUTPUT_DIR = ROOT / "Data" / "model_results" / "error_analysis"


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Input file is empty: {path}")
    return rows


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def split_sources(value: str) -> set[str]:
    return {
        token.strip()
        for token in re.split(r"\s*\|\|\s*|[;|]", value)
        if token.strip()
    }


def pair_key(row: dict[str, str]) -> str:
    gene_a, gene_b = ordered_pair(row["gene_a_id"], row["gene_b_id"])
    return f"{gene_a}_{gene_b}"


def read_label_sources() -> dict[str, dict[str, str]]:
    result = {}
    for row in read_rows(LABELS_FILE):
        result[pair_key(row)] = row
    return result


def score_bin(score: float) -> str:
    if score == 0:
        return "no_recorded_edge"
    if score < 0.7:
        return "0_to_0.7"
    if score < 0.9:
        return "0.7_to_0.9"
    return "0.9_to_1.0"


def error_type(true_label: int, predicted_label: int) -> str:
    if true_label == 1 and predicted_label == 1:
        return "TP"
    if true_label == 0 and predicted_label == 0:
        return "TN"
    if true_label == 0:
        return "FP"
    return "FN"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pair_features = {
        row["pair_id"]: row for row in read_rows(NONCONTEXT_FEATURES_FILE)
    }
    labels = read_label_sources()
    degree_by_gene = {}
    for row in read_rows(DEGREE_FILE):
        gene_id = row.get("entrez_id") or row.get("gene_id") or ""
        degree_value = (
            row.get("weighted_degree")
            or row.get("string_degree")
            or row.get("degree")
            or ""
        )
        if gene_id and degree_value:
            degree_by_gene[gene_id] = float(degree_value)

    noncontext_predictions = read_rows(NONCONTEXT_PREDICTIONS_FILE)
    string_counts = defaultdict(Counter)
    source_counts = defaultdict(Counter)
    gene_counts = defaultdict(Counter)
    source_observations = Counter()
    for prediction in noncontext_predictions:
        pair_id = prediction["pair_id"]
        if pair_id not in pair_features:
            raise ValueError(f"Prediction pair missing from test dataset: {pair_id}")
        feature = pair_features[pair_id]
        score = float(feature["string_score"])
        outcome = error_type(
            int(prediction["true_label"]), int(prediction["predicted_label"])
        )
        string_counts[score_bin(score)][outcome] += 1
        label = labels.get(pair_id)
        if label:
            source_field = (
                "sl_sources"
                if int(prediction["true_label"]) == 1
                else "nonsl_sources"
            )
            sources = split_sources(label[source_field])
        else:
            sources = set()
        if not sources:
            sources = {"unknown_or_unrecorded"}
        for source in sources:
            source_counts[source][outcome] += 1
            source_observations[source] += 1
        for id_column, name_column in (
            ("gene_a_id", "gene_a_name"),
            ("gene_b_id", "gene_b_name"),
        ):
            gene_id = prediction[id_column]
            gene_name = prediction[name_column]
            gene_counts[(gene_id, gene_name)][outcome] += 1

    string_rows = []
    for group, counts in sorted(string_counts.items()):
        total = sum(counts.values())
        string_rows.append(
            {
                "string_score_bin": group,
                "samples": total,
                "TP": counts["TP"],
                "FP": counts["FP"],
                "FN": counts["FN"],
                "TN": counts["TN"],
                "error_rate": (counts["FP"] + counts["FN"]) / total,
            }
        )
    write_rows(OUTPUT_DIR / "noncontextual_error_by_string.tsv", string_rows)

    source_rows = []
    for source, counts in sorted(source_counts.items()):
        total = sum(counts.values())
        source_rows.append(
            {
                "source": source,
                "samples_with_source": total,
                "FP": counts["FP"],
                "FN": counts["FN"],
                "TP": counts["TP"],
                "TN": counts["TN"],
                "error_rate": (counts["FP"] + counts["FN"]) / total,
                "source_occurrences_across_pairs": source_observations[source],
            }
        )
    write_rows(OUTPUT_DIR / "noncontextual_error_by_source.tsv", source_rows)

    gene_rows = []
    for (gene_id, gene_name), counts in gene_counts.items():
        fp = counts["FP"]
        fn = counts["FN"]
        if fp + fn == 0:
            continue
        gene_rows.append(
            {
                "gene_id": gene_id,
                "gene_name": gene_name,
                "false_positive_pairs": fp,
                "false_negative_pairs": fn,
                "total_error_pair_endpoints": fp + fn,
                "string_degree_candidate_universe": degree_by_gene.get(
                    gene_id, ""
                ),
            }
        )
    gene_rows.sort(
        key=lambda row: (
            -row["total_error_pair_endpoints"],
            -(
                float(row["string_degree_candidate_universe"])
                if row["string_degree_candidate_universe"] != ""
                else -1
            ),
            row["gene_id"],
        )
    )
    write_rows(OUTPUT_DIR / "top_genes_by_error.tsv", gene_rows[:200])

    context_rows = {row["sample_id"]: row for row in read_rows(CONTEXT_FEATURES_FILE)}
    contextual_predictions = read_rows(CONTEXT_PREDICTIONS_FILE)
    context_counts = defaultdict(Counter)
    for prediction in contextual_predictions:
        sample_id = prediction["sample_id"]
        if sample_id not in context_rows:
            raise ValueError(
                f"Contextual prediction missing from test dataset: {sample_id}"
            )
        row = context_rows[sample_id]
        context = row["context_model_id"]
        outcome = error_type(
            int(prediction["true_label"]), int(prediction["predicted_label"])
        )
        context_counts[context][outcome] += 1
        context_counts[context]["samples"] += 1
        context_counts[context]["SL"] += int(prediction["true_label"]) == 1
        context_counts[context]["NONSL"] += int(prediction["true_label"]) == 0
    context_output = []
    for context, counts in sorted(
        context_counts.items(), key=lambda item: (-item[1]["samples"], item[0])
    ):
        errors = counts["FP"] + counts["FN"]
        context_output.append(
            {
                "context_model_id": context,
                "cell_line_name": next(
                    row["cell_line_name"]
                    for row in contextual_predictions
                    if row["context_model_id"] == context
                ),
                "samples": counts["samples"],
                "SL": counts["SL"],
                "NONSL": counts["NONSL"],
                "TP": counts["TP"],
                "FP": counts["FP"],
                "FN": counts["FN"],
                "TN": counts["TN"],
                "error_rate": errors / counts["samples"],
                "ranking_metrics_defined": counts["SL"] > 0 and counts["NONSL"] > 0,
            }
        )
    write_rows(OUTPUT_DIR / "contextual_error_by_cell_line.tsv", context_output)
    print(f"Error analysis written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
