"""Replot the existing five-day layer diagnostics without changing scores.

Figure contract
---------------
Question: How do improvements in barrier-layer thickness relate to changes
in its bounding depths and in barrier detection?
Claim: Structural correction lowers MLD and ILD MSE in both periods, while
signed boundary biases and false/missed-barrier fractions respond differently.
Evidence: a,d = signed displacement; b,e = squared layer-depth error;
c,f = barrier-presence classification, all on common resolved-layer support.
Archetype: quantitative grid, two evaluation periods by three diagnostic roles.
Export: vector PDF/SVG, 300 dpi PNG, reproducible source data and measured QA.

Published references inform visual style only. No external values, graphical
assets, uncertainty estimates, or significance annotations are imported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from plot_support import require_matplotlib_panel_alignment


PERIODS = [("test_seen", "2019\u20132020"), ("later_seen", "2021\u20132023")]
METHODS = ["raw", "unconstrained_seedmean", "physical_seedmean"]
COLORS = {"raw": "#9C9C9C", "unconstrained_seedmean": "#EA7187", "physical_seedmean": "#417FA7"}
LABELS = {"raw": "Raw forecast", "unconstrained_seedmean": "T/S-only", "physical_seedmean": "Structural"}
PANELS = [
    {"title": "Layer-depth bias", "metrics": ["mld_bias_m", "ild_bias_m"],
     "categories": ["MLD", "ILD"], "ylabel": "Bias (m)", "factor": 1.,
     "limits": (-5., 1.), "ticks": [-5, -4, -3, -2, -1, 0, 1]},
    {"title": "Layer-depth MSE", "metrics": ["mld_error_MSE", "ild_error_MSE"],
     "categories": ["MLD", "ILD"], "ylabel": r"MSE (m$^2$)", "factor": 1.,
     "limits": (0., 400.), "ticks": [0, 100, 200, 300, 400]},
    {"title": "Barrier-presence errors", "metrics": ["false_barrier_fraction_all_valid", "missed_barrier_fraction_all_valid"],
     "categories": ["False\nbarrier", "Missed\nbarrier"], "ylabel": "Common columns (%)", "factor": 100.,
     "limits": (0., 25.), "ticks": [0, 5, 10, 15, 20, 25]},
]

STYLE_REFERENCES = [
    {"url": "https://www.nature.com/articles/s41467-024-50714-1/figures/1", "role": "Consistent method colors and grouped comparisons across panels"},
    {"url": "https://www.nature.com/articles/s41467-026-70140-9/figures/2", "role": "Grouped-bar spacing and restrained categorical color"},
    {"url": "https://www.nature.com/articles/s41467-024-48486-9/figures/4", "role": "Signed bar diagnostics and a clear zero reference"},
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scores(source: Path) -> tuple[pd.DataFrame, dict]:
    original = pd.read_csv(source)
    metrics = [v for p in PANELS for v in p["metrics"]]
    required = {"period", "method", "lead", "common_layer_columns", *metrics}
    if not required.issubset(original):
        raise ValueError(f"Missing columns: {sorted(required.difference(original))}")
    selected = original.loc[
        original.period.isin([p for p, _ in PERIODS]) &
        original.method.isin(METHODS) & (original.lead == 5)
    ].copy()
    if selected.duplicated(["period", "method", "lead"]).any() or len(selected) != 6:
        raise ValueError("Expected one five-day score row for each of two periods and three methods.")
    if not np.isfinite(selected[metrics + ["common_layer_columns"]].to_numpy()).all():
        raise ValueError("A required score is missing or nonfinite.")
    if (selected[["mld_error_MSE", "ild_error_MSE"]].to_numpy() < 0).any():
        raise ValueError("MSE must be nonnegative.")
    fractions = selected[["false_barrier_fraction_all_valid", "missed_barrier_fraction_all_valid"]].to_numpy()
    if ((fractions < 0) | (fractions > 1)).any():
        raise ValueError("Barrier fractions must lie in [0, 1].")
    for period, _ in PERIODS:
        part = selected.loc[selected.period == period]
        if set(part.method) != set(METHODS) or part.common_layer_columns.nunique() != 1:
            raise ValueError("Methods must share the declared resolved-layer support in each period.")
    checks = {
        "source_sha256": sha256(source), "input_rows": len(original), "selected_rows": len(selected),
        "selection": "Same two periods, five-day lead, and three methods as the existing figure; no additional exclusions",
        "plotted_values": 36, "seed_aggregation": "Existing means of three fitted corrector seed scores; raw is the shared upstream forecast",
        "common_support": "Resolved MLD/ILD in every compared method; inherited unchanged",
        "fraction_denominator": "All common valid columns; not conditionally normalized false-alarm or miss rates",
        "presence_threshold_m": 10,
        "uncertainty_exemption": "This descriptive mean-only figure preserves the original summaries. No seed spread, bootstrap interval, or significance symbol is inferred from mean-only rows.",
        "only_numeric_transform": "Barrier fractions multiplied by 100 for percentages",
        "style_references": STYLE_REFERENCES,
    }
    return selected, checks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manuscript-root", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--qa-dir", type=Path)
    args = parser.parse_args()
    root = args.manuscript_root.resolve()
    source = args.data or root / "derived/layer_paths_including_seedscore_means.csv"
    output = args.output_dir or root / "figures"
    qa = args.qa_dir or root / "figure_sources/Figure4"
    output.mkdir(parents=True, exist_ok=True)
    qa.mkdir(parents=True, exist_ok=True)
    selected, checks = load_scores(source)
    selected.to_csv(qa / "Figure4_source_data.csv", index=False, float_format="%.17g")
    scores = selected.set_index(["period", "method"])

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.6, "axes.labelsize": 9.5, "axes.titlesize": 9.6,
        "xtick.labelsize": 8.7, "ytick.labelsize": 8.5, "legend.fontsize": 9.0,
        "axes.linewidth": .7, "axes.edgecolor": "#444444", "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True, "axes.grid": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3., "ytick.major.size": 3.,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 300, "savefig.transparent": False, "figure.facecolor": "white",
        "axes.facecolor": "white", "mathtext.fontset": "dejavusans", "path.simplify": False,
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 5.25))
    fig.subplots_adjust(left=.135, right=.985, bottom=.105, top=.845, wspace=.48, hspace=.49)
    plotted = []
    bar_width = .21
    for row, (period, _) in enumerate(PERIODS):
        for col, panel in enumerate(PANELS):
            ax = axes[row, col]
            panel_id = chr(97 + row * 3 + col)
            group_centers = np.arange(2, dtype=float)
            for j, method in enumerate(METHODS):
                raw_values = scores.loc[(period, method), panel["metrics"]].to_numpy(dtype=float)
                values = raw_values * panel["factor"]
                bars = ax.bar(group_centers + (j - 1) * .23, values, width=bar_width,
                              color=COLORS[method], edgecolor="white", linewidth=.35,
                              label=LABELS[method], zorder=3)
                if not np.array_equal(np.array([bar.get_height() for bar in bars]), values):
                    raise AssertionError("A plotted bar differs from its source score.")
                for category, metric, raw_value, value in zip(panel["categories"], panel["metrics"], raw_values, values):
                    if not panel["limits"][0] <= value <= panel["limits"][1]:
                        raise AssertionError("The axis would clip a score.")
                    plotted.append({"panel": panel_id, "period": period, "method": method,
                                    "lead_days": 5, "category": category.replace("\n", " "),
                                    "metric": metric, "raw_value": float(raw_value),
                                    "displayed_value": float(value), "scale_factor": panel["factor"]})
            ax.set(xlim=(-.55, 1.55), ylim=panel["limits"], yticks=panel["ticks"],
                   xticks=group_centers, xticklabels=panel["categories"], ylabel=panel["ylabel"])
            ax.tick_params(axis="x", pad=5)
            ax.tick_params(axis="y", pad=3)
            ax.grid(axis="y", color="#E5E8EB", linewidth=.55, zorder=0)
            if col == 0:
                ax.axhline(0, color="#333333", linewidth=.9, zorder=4)
            if row == 0:
                ax.set_title(panel["title"], pad=11.)
            ax.annotate(panel_id, xy=(0, 1), xycoords="axes fraction", xytext=(-10., 4.5),
                        textcoords="offset points", ha="left", va="bottom", fontsize=10.,
                        fontweight="bold", annotation_clip=False)
            ax.minorticks_off()
    for row, (_, period_label) in enumerate(PERIODS):
        bounds = axes[row, 0].get_position()
        fig.text(.018, (bounds.y0 + bounds.y1) / 2, period_label, rotation=90,
                 rotation_mode="anchor", ha="center", va="center", fontsize=10., fontweight="medium")
    handles = [Patch(facecolor=COLORS[m], edgecolor="white", linewidth=.35, label=LABELS[m]) for m in METHODS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.56, .985), ncol=3,
               frameon=False, handlelength=1.6, handleheight=.85, columnspacing=2.1,
               handletextpad=.6, borderaxespad=0.)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig, json_out=qa / "Figure4.alignment.json", overlay_svg=qa / "Figure4.alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True,
        axes=axes.ravel().tolist(),
    )
    fig.savefig(output / "Figure4.pdf", dpi=300, facecolor="white",
                metadata={"Title": "Figure 4. Five-day layer-depth and barrier-presence errors"})
    fig.savefig(output / "Figure4.svg", dpi=300, facecolor="white")
    fig.savefig(output / "Figure4.png", dpi=300, facecolor="white")
    plt.close(fig)
    if len(plotted) != 36:
        raise AssertionError("The original 36 plotted values were not retained.")
    pd.DataFrame(plotted).to_csv(qa / "Figure4_plotted_values.csv", index=False, float_format="%.17g")
    checks.update({"width_in": 7.05, "height_in": 5.25, "dpi": 300,
                   "method_colors": COLORS, "all_36_bar_heights_verified": True,
                   "pdf_sha256": sha256(output / "Figure4.pdf"),
                   "panel_roles": {"a,d": "Signed boundary displacement", "b,e": "MLD/ILD squared accuracy", "c,f": "Barrier-presence errors"}})
    (qa / "Figure4.data_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_pdf": str(output / "Figure4.pdf"), "bars_verified": 36,
                      "data_rows": len(selected), "dpi": 300}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
