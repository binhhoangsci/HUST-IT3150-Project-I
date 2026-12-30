import csv
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
FIGURES = Path(__file__).resolve().parent / "figures"
RESULTS = ROOT / "Data" / "model_results"
NAVY = "#153451"
TEAL = "#07818a"
GOLD = "#d99a25"
SLATE = "#63758d"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def draw_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(16, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.5,
        0.95,
        "TỪ DỮ LIỆU GỐC ĐẾN DỰ ĐOÁN CẶP GENE",
        ha="center",
        va="center",
        fontsize=25,
        fontweight="bold",
        color=NAVY,
    )

    boxes = {
        "syn": (0.03, 0.72, 0.2, 0.15, "SynLethDB", "SL/NONSL evidence\nEntrez gene pairs"),
        "dep": (0.03, 0.43, 0.2, 0.15, "DepMap", "CRISPR + expression\nModelID × gene"),
        "string": (0.03, 0.14, 0.2, 0.15, "STRING", "Functional links\nscore 0–1000"),
        "prep": (0.31, 0.39, 0.23, 0.25, "Chuẩn hóa & tích hợp", "Pair IDs • label conflicts\nID mapping • missingness"),
        "noncontext": (0.63, 0.72, 0.2, 0.15, "Non-contextual", "Median DepMap per gene\n10 → 5 pair features"),
        "context": (0.63, 0.43, 0.2, 0.15, "Contextual", "(pair, ModelID)\n208,419 rows • 22 models"),
        "graph": (0.63, 0.14, 0.2, 0.15, "STRING graph", "11,828 nodes • 172,368 edges\n4 node features"),
        "eval": (0.85, 0.39, 0.13, 0.25, "Đánh giá", "Pair-disjoint\n5-fold CV\nF1 / AP / ROC-AUC"),
    }

    connections = [
        ((0.23, 0.80), (0.31, 0.61)),
        ((0.23, 0.505), (0.31, 0.515)),
        ((0.23, 0.215), (0.31, 0.43)),
        ((0.54, 0.60), (0.63, 0.795)),
        ((0.54, 0.515), (0.63, 0.505)),
        ((0.54, 0.43), (0.63, 0.215)),
        ((0.83, 0.795), (0.85, 0.62)),
        ((0.83, 0.505), (0.85, 0.515)),
        ((0.83, 0.215), (0.85, 0.43)),
    ]
    for source, target in connections:
        ax.annotate(
            "",
            xy=target,
            xytext=source,
            arrowprops={
                "arrowstyle": "-|>",
                "mutation_scale": 15,
                "linewidth": 1.5,
                "color": SLATE,
            },
            zorder=3,
            )

    for x, y, width, height, title, detail in boxes.values():
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.012,rounding_size=0.018",
                facecolor="white",
                edgecolor=TEAL,
                linewidth=2,
                zorder=2,
            )
        )
        ax.text(
            x + width / 2,
            y + height * 0.72,
            title,
            ha="center",
            va="center",
            fontsize=16,
            fontweight="bold",
            color=NAVY,
            zorder=5,
        )
        ax.text(
            x + width / 2,
            y + height * 0.28,
            detail,
            ha="center",
            va="center",
            fontsize=12.5,
            color=SLATE,
            zorder=5,
        )

    fig.savefig(FIGURES / "pipeline.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def draw_f1_comparison() -> None:
    summary = read_tsv(RESULTS / "five_feature_models" / "test_summary.tsv")
    f1_lookup = {
        (row["dataset"], row["model"], row["training_stage"]): float(row["f1"])
        for row in summary
    }
    gnn_rows = read_tsv(RESULTS / "gnn" / "noncontextual" / "baseline" / "metrics.tsv")
    mlp_rows = read_tsv(RESULTS / "mlp_pair_baseline" / "metrics.tsv")
    gcn_f1 = float(next(row["f1"] for row in gnn_rows if row["stage"] == "test"))
    mlp_f1 = float(next(row["f1"] for row in mlp_rows if row["stage"] == "test"))

    groups = {
        "Non-contextual": [
            ("LR baseline", f1_lookup[("noncontextual", "LogisticRegression", "baseline")]),
            ("LR tuned", f1_lookup[("noncontextual", "LogisticRegression", "tuned")]),
            ("XGB baseline", f1_lookup[("noncontextual", "XGBClassifier", "baseline")]),
            ("XGB tuned", f1_lookup[("noncontextual", "XGBClassifier", "tuned")]),
            ("Pair MLP", mlp_f1),
            ("GCN*", gcn_f1),
        ],
        "Contextual": [
            ("LR baseline", f1_lookup[("contextual", "LogisticRegression", "baseline")]),
            ("LR tuned", f1_lookup[("contextual", "LogisticRegression", "tuned")]),
            ("XGB baseline", f1_lookup[("contextual", "XGBClassifier", "baseline")]),
            ("XGB tuned", f1_lookup[("contextual", "XGBClassifier", "tuned")]),
        ],
    }
    colors = ["#5d88b2", GOLD, TEAL, GOLD, NAVY, NAVY]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    fig.suptitle("F1 test theo mô hình (bộ 5 feature)", fontsize=21, fontweight="bold", color=NAVY)
    for ax, (title, items) in zip(axes, groups.items()):
        labels, values = zip(*items)
        bars = ax.bar(range(len(values)), values, color=colors[: len(values)], width=0.68)
        ax.set_title(title, fontsize=18, fontweight="bold", color=NAVY)
        ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.02,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=10,
                color=NAVY,
            )
    axes[0].set_ylabel("F1 trên test", fontsize=13)
    fig.text(
        0.5,
        0.015,
        "* GCN chỉ có kết quả non-contextual mới; contextual GNN chưa hoàn tất. Test đã được xem trước đây.",
        ha="center",
        fontsize=10,
        color=SLATE,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    fig.savefig(FIGURES / "f1_model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def draw_feature_importance_and_confusion() -> None:
    model_dir = RESULTS / "five_feature_models" / "noncontextual" / "tuned"
    parameters = json.loads((model_dir / "selected_parameters.json").read_text(encoding="utf-8"))
    features = parameters["features"]
    model = joblib.load(model_dir / "XGBClassifier_tuned.joblib")
    importances = np.asarray(model.feature_importances_, dtype=float) * 100
    metrics = read_tsv(model_dir / "test_metrics.tsv")
    xgb_metrics = next(row for row in metrics if row["model"] == "XGBClassifier")
    confusion = np.asarray(
        [
            [int(xgb_metrics["tn"]), int(xgb_metrics["fp"])],
            [int(xgb_metrics["fn"]), int(xgb_metrics["tp"])],
        ]
    )
    display_names = {
        "crispr_min": "CRISPR min",
        "crispr_max": "CRISPR max",
        "expression_min": "Expression min",
        "expression_max": "Expression max",
        "string_score": "STRING score",
    }
    order = np.argsort(importances)
    fig, (importance_ax, confusion_ax) = plt.subplots(
        1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    importance_ax.barh(
        [display_names[features[index]] for index in order],
        importances[order],
        color=[GOLD if features[index] == "string_score" else TEAL for index in order],
    )
    importance_ax.set_title("XGBoost tuned: feature importance", fontsize=15, fontweight="bold", color=NAVY)
    importance_ax.set_xlabel("Tỷ trọng gain (%)")
    importance_ax.grid(axis="x", alpha=0.25)
    importance_ax.set_axisbelow(True)
    for position, index in enumerate(order):
        importance_ax.text(importances[index] + 0.6, position, f"{importances[index]:.1f}%", va="center")

    image = confusion_ax.imshow(confusion, cmap="Blues")
    confusion_ax.set_title("Confusion matrix (non-contextual test)", fontsize=14, fontweight="bold", color=NAVY)
    confusion_ax.set_xticks([0, 1], ["NONSL", "SL"])
    confusion_ax.set_yticks([0, 1], ["NONSL", "SL"])
    confusion_ax.set_xlabel("Dự đoán")
    confusion_ax.set_ylabel("Nhãn thật")
    midpoint = confusion.max() / 2
    for row in range(2):
        for column in range(2):
            color = "white" if confusion[row, column] > midpoint else NAVY
            confusion_ax.text(
                column,
                row,
                f"{confusion[row, column]:,}",
                ha="center",
                va="center",
                color=color,
                fontsize=13,
                fontweight="bold",
            )
    fig.colorbar(image, ax=confusion_ax, fraction=0.046, pad=0.04)
    fig.text(
        0.5,
        0.015,
        f"Importance là gain nội bộ của model, không phải tác động nhân quả; confusion matrix dùng threshold CV={float(xgb_metrics['threshold']):.2f}.",
        ha="center",
        fontsize=9.5,
        color=SLATE,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIGURES / "feature_importance_confusion.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    draw_pipeline()
    draw_f1_comparison()
    draw_feature_importance_and_confusion()


if __name__ == "__main__":
    main()