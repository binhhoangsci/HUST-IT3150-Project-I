import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "contextual_dataset_builder", ROOT / "11_build_contextual_pair_dataset.py"
)
if SPEC is None or SPEC.loader is None:
    raise ImportError("Cannot load 11_build_contextual_pair_dataset.py")
CONTEXTUAL_BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONTEXTUAL_BUILDER)


class ContextCellLineMappingTests(unittest.TestCase):
    def test_curated_mda468_alias_maps_only_to_unique_depmap_model(self):
        aliases = {"MDAMB468": {"ACH-000849"}}
        self.assertEqual(
            CONTEXTUAL_BUILDER.resolve_model_ids("MDA468", aliases),
            {"ACH-000849"},
        )

    def test_ambiguous_similar_names_are_not_fuzzy_mapped(self):
        aliases = {
            "RPE1SS48": {"ACH-002462"},
            "RPE1SS77": {"ACH-002463"},
        }
        self.assertEqual(
            CONTEXTUAL_BUILDER.resolve_model_ids("RPE1", aliases),
            set(),
        )

    def test_direct_normalized_match_takes_precedence(self):
        aliases = {
            "MDA468": {"ACH-DIRECT"},
            "MDAMB468": {"ACH-CURATED"},
        }
        self.assertEqual(
            CONTEXTUAL_BUILDER.resolve_model_ids("MDA468", aliases),
            {"ACH-DIRECT"},
        )


if __name__ == "__main__":
    unittest.main()
