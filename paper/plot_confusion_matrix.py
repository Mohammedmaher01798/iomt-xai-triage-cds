"""
Reproduce the test-split confusion-matrix figure used in the paper (Fig. "confusion matrix", ai_based_v3.tex).

Usage (from the project root or from paper/):
    python paper/plot_confusion_matrix.py                 # writes paper/confusion_matrix.pdf and .png
    python paper/plot_confusion_matrix.py --outdir OUT    # write somewhere else (e.g. to compare)

Reads   medtriage-backend/results/tier1_metrics.json  (read-only; results/ is never written)
          -> test.<model>.confusion_matrix  {"labels": [...], "rows_true_cols_pred": [[...]]}
Writes  <outdir>/confusion_matrix.pdf   (vector, included by the paper)
        <outdir>/confusion_matrix.png   (300 DPI raster copy)

Cells show the raw count (bold) and the row-normalized percentage (share of each true class);
colour encodes the row-normalized percentage. Default model is the frozen predictor (XGBoost).
Before plotting, the matrix is checked against the JSON's own test class counts and test accuracy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
METRICS = os.path.join(ROOT, "medtriage-backend", "results", "tier1_metrics.json")

DARK = "#0f172a"   # count text on light cells
MUTED = "#334155"  # percentage text on light cells


def load_matrix(path: str, model: str):
    with open(path, "r", encoding="utf-8") as f:  # read-only
        data = json.load(f)
    cm_block = data["test"][model]["confusion_matrix"]
    labels = list(cm_block["labels"])
    cm = np.asarray(cm_block["rows_true_cols_pred"], dtype=int)

    # Consistency checks against the same JSON (fail loudly instead of plotting a wrong figure).
    expected_counts = data["dataset"]["test_class_counts"]
    row_sums = dict(zip(labels, cm.sum(axis=1).tolist()))
    if row_sums != {k: int(expected_counts[k]) for k in labels}:
        sys.exit(f"Row sums {row_sums} do not match test_class_counts {expected_counts}")
    acc = np.trace(cm) / cm.sum()
    reported = data["test"][model]["metrics"].get("accuracy")
    reported = reported.get("point", reported.get("value")) if isinstance(reported, dict) else reported
    if reported is not None and abs(acc - float(reported)) > 5e-4:
        sys.exit(f"Accuracy from matrix {acc:.4f} differs from reported {reported}")
    return labels, cm, acc


def plot(labels, cm, outdir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType (editable text, no Type 3 fonts)
    row_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
    n = len(labels)

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)

    # white gutters between cells
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(n):
        for j in range(n):
            light = row_pct[i, j] >= 55
            ax.text(j, i - 0.12, f"{cm[i, j]}", ha="center", va="center", fontsize=13,
                    fontweight="bold", color="white" if light else DARK)
            ax.text(j, i + 0.23, f"{row_pct[i, j]:.1f}%", ha="center", va="center", fontsize=8.5,
                    color="white" if light else MUTED)

    ax.set_xticks(range(n), labels, fontsize=10)
    ax.set_yticks(range(n), [f"{lab}\n(n={int(cm[i].sum())})" for i, lab in enumerate(labels)], fontsize=10)
    ax.tick_params(length=0)
    ax.set_xlabel("Predicted class", fontsize=10)
    ax.set_ylabel("True class", fontsize=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035)
    cbar.set_label("Row-normalized (%)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    os.makedirs(outdir, exist_ok=True)
    pdf = os.path.join(outdir, "confusion_matrix.pdf")
    png = os.path.join(outdir, "confusion_matrix.png")
    fig.savefig(pdf, bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf, png


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", default=METRICS, help="path to tier1_metrics.json (opened read-only)")
    ap.add_argument("--model", default="XGBoost", help="model key under test/ (default: frozen predictor)")
    ap.add_argument("--outdir", default=HERE, help="output folder (default: paper/)")
    args = ap.parse_args()

    labels, cm, acc = load_matrix(args.metrics, args.model)
    crit = labels.index("Critical")
    print(f"{args.model} test confusion matrix (rows=true, cols=pred) {labels}:")
    print(cm.tolist())
    print(f"accuracy {acc:.4f}; Critical recall {cm[crit, crit] / cm[crit].sum():.4f}; "
          f"missed Critical {int(cm[crit].sum() - cm[crit, crit])}/{int(cm[crit].sum())}")
    for p in plot(labels, cm, args.outdir):
        print("wrote", os.path.relpath(p, ROOT))


if __name__ == "__main__":
    main()
