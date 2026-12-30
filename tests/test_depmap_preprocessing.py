import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "depmap_preprocessing", ROOT / "02_preprocess_depmap.py"
)
if SPEC is None or SPEC.loader is None:
    raise ImportError("Cannot load 02_preprocess_depmap.py")
DEPMAP_PREPROCESSING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DEPMAP_PREPROCESSING)


class DepMapHeaderTests(unittest.TestCase):
    def test_feature_matrix_resolves_model_columns_by_name(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            source_path = temporary_path / "expression.csv"
            output_path = temporary_path / "features.tsv"
            with source_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(
                    [
                        "GENE_A (101)",
                        "IsDefaultEntryForModel",
                        "ModelID",
                        "Metadata",
                    ]
                )
                writer.writerow(["2.5", "No", "ACH-1", "nondefault"])
                writer.writerow(["3.5", "Yes", "ACH-1", "default"])
                writer.writerow(["4.5", "Yes", "ACH-2", "other model"])

            model_count, missing_count = DEPMAP_PREPROCESSING.write_feature_matrix(
                source_path=source_path,
                output_path=output_path,
                selected_models={"ACH-1"},
                selected_gene_ids=["101"],
                source_gene_columns={"101": 0},
                model_id_column="ModelID",
                default_entry_column="IsDefaultEntryForModel",
            )

            self.assertEqual(model_count, 1)
            self.assertEqual(missing_count, 0)
            with output_path.open("r", encoding="utf-8", newline="") as file:
                rows = list(csv.reader(file, delimiter="\t"))
            self.assertEqual(rows, [["ModelID", "101"], ["ACH-1", "3.5"]])

    def test_crispr_model_ids_resolve_named_column(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "crispr.csv"
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Gene", "ModelID"])
                writer.writerow(["GENE_A (101)", "ACH-1"])
            self.assertEqual(
                DEPMAP_PREPROCESSING.read_crispr_model_ids(path),
                {"ACH-1"},
            )

    def test_crispr_model_ids_support_depmap_blank_first_header(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "crispr.csv"
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["", "GENE_A (101)"])
                writer.writerow(["ACH-1", "2.5"])
            self.assertEqual(
                DEPMAP_PREPROCESSING.read_crispr_model_ids(path),
                {"ACH-1"},
            )


if __name__ == "__main__":
    unittest.main()
