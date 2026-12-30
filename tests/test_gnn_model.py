import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "gnn_runner", ROOT / "16_run_gnn_models.py"
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("Could not load GNN runner for tests")
GNN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GNN)
TUNER_SPEC = importlib.util.spec_from_file_location(
    "gnn_tuner", ROOT / "17_tune_gnn_models.py"
)
if TUNER_SPEC is None or TUNER_SPEC.loader is None:
    raise RuntimeError("Could not load GNN tuner for tests")
TUNER = importlib.util.module_from_spec(TUNER_SPEC)
TUNER_SPEC.loader.exec_module(TUNER)


class GCNLinkPredictorTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        edge_pairs = torch.tensor(
            [[0, 1], [1, 2], [2, 3]], dtype=torch.int32
        ).numpy()
        edge_weights = torch.tensor([0.9, 0.8, 0.7]).numpy()
        self.adjacency = GNN.make_normalized_adjacency(
            4, edge_pairs, edge_weights
        )
        self.features = torch.randn(4, 5)
        self.aggregated = torch.sparse.mm(self.adjacency, self.features)
        self.model = GNN.GCNLinkPredictor(
            input_dim=5, hidden_dim=8, dropout=0.0
        )
        self.pair_string_features = torch.tensor(
            [[0.8, 1.0], [0.2, 1.0]], dtype=torch.float32
        )

    def test_graph_adjacency_is_symmetric_and_finite(self) -> None:
        dense = self.adjacency.to_dense()
        torch.testing.assert_close(dense, dense.T)
        self.assertTrue(torch.isfinite(dense).all())
        self.assertTrue(torch.all(torch.diagonal(dense) > 0))

    def test_pair_prediction_is_order_invariant_and_trainable(self) -> None:
        self.model.eval()
        pair_indices = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
        reversed_pairs = pair_indices.flip(0)
        logits = self.model(
            self.aggregated,
            self.adjacency,
            pair_indices,
            self.pair_string_features,
        )
        reversed_logits = self.model(
            self.aggregated,
            self.adjacency,
            reversed_pairs,
            self.pair_string_features,
        )
        torch.testing.assert_close(logits, reversed_logits)

        self.model.train()
        loss = self.model(
            self.aggregated,
            self.adjacency,
            pair_indices,
            self.pair_string_features,
        ).square().mean()
        loss.backward()
        self.assertTrue(
            all(
                parameter.grad is not None
                and torch.isfinite(parameter.grad).all()
                for parameter in self.model.parameters()
            )
        )

    def test_one_class_context_metrics_leave_ranking_metrics_undefined(self) -> None:
        metrics = GNN.classification_metrics(
            np.asarray([0, 0]), np.asarray([0.1, 0.2]), threshold=0.5
        )
        self.assertIsNone(metrics["roc_auc"])
        self.assertIsNone(metrics["average_precision"])

    def test_contextual_tuning_folds_keep_each_pair_in_one_fold(self) -> None:
        rows = []
        for pair_index in range(50):
            for context_index in range(2):
                rows.append(
                    {
                        "pair_id": f"pair-{pair_index}",
                        "label": str(pair_index % 2),
                    }
                )
        folds = TUNER.make_folds("contextual", rows)
        self.assertEqual(len(folds), 5)
        for fit_indices, score_indices in folds:
            fit_pairs = {rows[index]["pair_id"] for index in fit_indices}
            score_pairs = {rows[index]["pair_id"] for index in score_indices}
            self.assertFalse(fit_pairs.intersection(score_pairs))
            self.assertEqual(
                {rows[index]["label"] for index in score_indices}, {"0", "1"}
            )

    def test_constant_expression_missing_indicator_is_not_a_node_feature(self) -> None:
        features, metadata = GNN.make_noncontext_features(
            np.asarray(
                [
                    [-0.5, 2.0, 0.1, 0.0],
                    [-0.2, 3.0, 0.2, 0.0],
                    [-0.8, 4.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            ),
            weighted_degree=np.asarray([1.0, 2.0, 3.0]),
            training_node_indices=np.asarray([0, 1, 2]),
        )
        self.assertEqual(features.shape[1], 4)
        self.assertNotIn("expression_missing_fraction", metadata["columns"])

    def test_string_pair_features_are_encoded(self) -> None:
        rows = [
            {
                "pair_id": "1_2",
                "gene_a_id": "1",
                "gene_b_id": "2",
                "label": "1",
                "string_score": "0.91",
                "string_has_recorded_edge": "1",
            }
        ]
        _, _, _, string_features = GNN.encode_rows(
            rows, {"1": 0, "2": 1}
        )
        torch.testing.assert_close(
            string_features, torch.tensor([[0.91, 1.0]])
        )


if __name__ == "__main__":
    unittest.main()
