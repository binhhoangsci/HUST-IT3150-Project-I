# Synthetic Lethality gene-pair prediction

This repository builds and evaluates models that classify a gene pair as recorded SL or NONSL using SynLethDB labels, DepMap CRISPR/expression measurements, and STRING functional-association scores. A model score is a prioritization signal, not experimental proof that a pair is synthetically lethal.

## Quick start (Windows PowerShell)

Run commands from the repository root. Python 3.11+ is recommended.

```powershell
python -m pip install -r requirements.txt
python .\01_preprocess_labels.py
python .\02_preprocess_depmap.py
python .\03_analyze_gene_universe.py --skip-enrichment
python .\04_build_pair_dataset.py
python .\05_add_string_pair_features.py
python .\11_build_contextual_pair_dataset.py
```

`01` and `02` need the SynLethDB source tables and DepMap CRISPR, expression, and `Model.csv` files in `Data\`. The two STRING v12.5 `.gz` files must also be present for `05` and the graph models. `03` needs Internet access for GO/pathway enrichment unless `--skip-enrichment` is used. It also recomputes label-distribution and STRING-centrality summaries.

The resulting tabular datasets are in `Data\model_dataset_final\` (non-contextual pair rows) and `Data\contextual_model_dataset\` (pair-by-DepMap-model rows). Run the core baselines and tuning after building the data:

```powershell
python .\06_train_logistic_regression.py
python .\08_train_xgboost.py
python .\09_tune_hyperparameters.py
python .\12_train_contextual_baselines.py
python .\13_tune_contextual_hyperparameters.py
python .\14_evaluate_tuned_contextual_models.py
python .\15_run_five_feature_models.py
```

For GNN runs, install the additional dependency and then run:

```powershell
python -m pip install -r requirements-gnn.txt
python .\16_run_gnn_models.py
python .\17_tune_gnn_models.py
```

Focused follow-up analyses:

```powershell
python .\18_source_filtered_benchmark.py
python .\19_gene_cold_start_benchmark.py
python .\20_context_cold_start_benchmark.py
python .\21_mlp_pair_baseline.py
python .\22_error_analysis.py
```

The follow-up scripts use existing split files and write results under `Data\model_results\`. Run them after rebuilding the corresponding datasets and model predictions. They do not create an independent external test set.

Run the available unit tests with:

```powershell
python -m unittest discover -s tests -v
```

## What the tasks mean

- **Non-contextual:** one unordered gene pair per example. The current split is pair-disjoint, but genes may occur in multiple splits (warm-start).
- **Contextual:** one gene pair in one DepMap model/cell line. The standard split groups by pair; it does not hold out entire cell lines.
- Cell-line mapping normalizes case/punctuation and uses one curated `MDA468` → `MDA-MB-468` alias only when it resolves uniquely. Other unmapped names are not fuzzy-matched; the benchmark-reference lines HeLa and 293T are absent from the current common DepMap model set, while RPE1 maps ambiguously to several submodels. The current contextual dataset therefore remains a selected, non-representative subset.
- Latest rebuilt contextual snapshot: 208,419 pair-context rows, 107,213 unique pairs, 22 models; train/validation/test sizes are 145,893/31,263/31,263. Test has 2,655 SL and 28,608 NONSL labels.
- **CV2/CV3:** the gene cold-start script partitions genes into folds. CV2 scores pairs with one unseen gene; CV3 scores pairs with both genes unseen. These are exploratory cross-validation diagnostics on the existing training pool.
- **Cold-context:** the context benchmark holds out whole DepMap models, and reports both context-only holdout and a stricter context-plus-pair-disjoint variant. It also compares raw inputs with unsupervised within-context z-scoring.
- **Source sensitivity:** the source-filtered benchmark retains a pair only when its assigned label has at least one source in an explicit experimental-screen whitelist and no experimental evidence supports the opposite label. This is a sensitivity analysis, not a manually curated gold-standard set.

## Interpretation limits

- SynLethDB includes computational predictions and text-mining sources; the main benchmark does not filter them. NONSL means a pair is labeled NONSL by the source tables and project rules, not that it is negative in every cell line or assay. Unlabeled pairs are unknown, not NONSL.
- The random pair split and existing test results have already been examined in project reports. Treat reported test scores as exploratory, not as final estimates from an untouched holdout. Use external validation or nested evaluation for a final performance claim.
- Results are affected by unequal source and cell-line coverage. Report label counts, per-context metrics, and ranking metrics (ROC-AUC and Average Precision) alongside threshold-dependent scores. Ranking metrics are undefined for a context containing only one class.
- Current model inputs are limited to CRISPR gene effect, RNA expression, and STRING combined score. Mutation/CNV, paralog similarity, GO/pathway similarity as pair features, mutual exclusivity, and cell-line-specific perturbation validation have not been integrated.
- Contextual test samples are highly concentrated in K-562 and JURKAT, and many test cell lines contain only one label. Treat per-cell-line threshold metrics cautiously; prioritize class counts and Average Precision where both labels exist.
- The refreshed non-contextual GCN baseline reached the 600-epoch cap (test F1/AP 0.784/0.861; validation AP was still rising). The contextual run was interrupted before test evaluation, and GNN tuning has not been rerun. Treat old contextual/tuned GNN metrics as historical.
- The current GNN graph has 11,828 nodes and 172,368 STRING edges; its node input has four features (CRISPR, expression, CRISPR-missing fraction, and log weighted STRING degree). The wider 18,365-gene analysis universe is reduced to genes with labels and both DepMap measurements for GNN training. Older `summary.tsv`/`tuned_summary.tsv` and contextual metadata describe a prior snapshot (11,749 nodes, 171,212 edges, 21 models, five inputs); do not report those counts as current.
- The GCN uses a STRING graph with node-level features and direct pair-level STRING inputs; it still has no explicit raw-feature residual path. The pair MLP uses pair-level features without a graph. These are useful comparisons, not a controlled ablation of graph edges alone.

## Documentation

[`TECHNICAL_REPORT.md`](./TECHNICAL_REPORT.md) contains the detailed methodology, historical results, feature definitions, and biological interpretation. Re-run the relevant scripts before treating its recorded metrics as current after regenerating any inputs.

Regenerate the three PNG figures used by the Beamer slides with `python .\Reports\generate_sl_figures.py` from the repository root.
