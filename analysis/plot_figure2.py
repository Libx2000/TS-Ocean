"""Redraw Figure 2 from committed scores; only visual styling is revised.

Run with Python, NumPy, pandas and Matplotlib. The adjacent panel-alignment
helper validates final axes geometry before exporting the vector figure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.patches import ConnectionPatch
import numpy as np
import pandas as pd

from plot_support import require_matplotlib_panel_alignment


REFERENCE_URL = "https://www.nature.com/articles/s41467-025-57389-2/figures/2"
LEADS = [1, 3, 5, 7, 10]
PERIODS = [
    ("test_seen", "2019\u20132020; 144 initializations"),
    ("later_seen", "2021\u20132023; 217 initializations"),
]
# The blue/coral signal pair and neutral dashed baseline follow the reference.
# Two additional muted colors and line patterns distinguish numerical controls.
STYLES = {
    "raw": dict(label="Raw", color="#8C8C8C", linestyle=(0, (4, 2.4)), linewidth=1.6, zorder=2),
    "joint_reference": dict(label="Joint repair", color="#8F80A7", linestyle=(0, (4, 1.5)), linewidth=1.6, zorder=4),
    "mixing_full": dict(label="Full mixing", color="#B7A06B", linestyle="-", linewidth=1.6, zorder=3),
    "unconstrained_seedmean": dict(label="T/S-only", color="#EA7187", linestyle="-", linewidth=1.8, zorder=5),
    "physical_seedmean": dict(label="Structural", color="#417FA7", linestyle="-", linewidth=2.0, zorder=6),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scores(source: Path) -> tuple[pd.DataFrame, dict]:
    original = pd.read_csv(source)
    selected = original.loc[
        original["period"].isin([p[0] for p in PERIODS])
        & original["method"].isin(STYLES)
        & original["region"].eq("core")
        & np.isclose(original["temperature_threshold_c"], 0.2, rtol=0, atol=1e-12)
    ].copy()
    keys = ["period", "method", "lead"]
    if len(selected) != 50 or selected.duplicated(keys).any():
        raise ValueError("Expected exactly two periods x five methods x five leads.")
    for period, _ in PERIODS:
        for method in STYLES:
            part = selected.loc[(selected.period == period) & (selected.method == method)].sort_values("lead")
            if part.lead.tolist() != LEADS:
                raise ValueError(f"Incomplete or unexpected lead support: {period}, {method}")
            if not np.isfinite(part[["N2_MAE", "blt_MAE"]].to_numpy()).all():
                raise ValueError("Nonfinite forecast scores are not allowed.")
    selected = selected.sort_values(keys).reset_index(drop=True)
    checks = {
        "input_rows": len(original), "selected_rows": len(selected),
        "selection": "core region, 0.2 deg C criterion, two published periods and five existing curves",
        "evaluated_leads_days": LEADS,
        "number_of_plotted_values": 100,
        "seed_aggregation": "Means of three previously computed seed scores, not means of forecast fields",
        "uncertainty_exemption": "Descriptive mean-score figure; paired bootstrap intervals remain in Figure 3. No uncertainty bands are fabricated from mean-only summaries.",
        "smoothing": False, "new_leads": False,
        "units": {"N2_MAE": "s^-2, displayed multiplied by 1e5", "blt_MAE": "m"},
        "source_sha256": sha256(source),
    }
    return selected, checks


def endpoint_detail(ax, frame, metric, factor, panel):
    """Magnify measured day-10 endpoints without inventing intermediate leads."""
    if metric == "N2_MAE":
        methods = ["joint_reference", "mixing_full"]
        bounds = [.56, .09, .40, .20]
        digits = 5
    else:
        methods = ["raw", "joint_reference", "mixing_full", "unconstrained_seedmean"]
        bounds = [.54, .095, .42, .30]
        digits = 2
    selected = frame.loc[(frame.lead == 10) & frame.method.isin(methods)].set_index("method")
    values = selected.loc[methods, metric].to_numpy() * factor
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo
    assert span > 0
    detail = ax.inset_axes(bounds)
    detail.set_gid("endpoint-detail-" + panel)
    short_labels = {"raw": "Raw", "joint_reference": "Joint", "mixing_full": "Mix", "unconstrained_seedmean": "T/S"}
    detail.set(xlim=(-.5, len(methods) - .5), ylim=(lo - .30 * span, hi + .30 * span),
               xticks=range(len(methods)), xticklabels=[short_labels[m] for m in methods])
    # Every point is a measured day-10 endpoint. Categorical method positions
    # separate nearly coincident marks without changing any measured value.
    records = []
    for position, (method, value) in enumerate(zip(methods, values)):
        color = STYLES[method]["color"]
        detail.plot([position], [value], linestyle="none", marker="_", markersize=10,
                    markeredgewidth=1.5, color=color, zorder=4)
        detail.plot([position], [value], linestyle="none", marker="o", markersize=3.2,
                    markeredgewidth=.55, markeredgecolor=color, markerfacecolor=color, zorder=5)
        records.append({"panel": panel, "period": frame.period.iloc[0], "method": method,
                        "lead": 10, "metric": metric, "raw_value": float(selected.loc[method, metric]),
                        "displayed_value": float(value)})
    if metric == "N2_MAE":
        detail.set_yticks([lo, hi])
    else:
        detail.set_yticks(np.linspace(lo, hi, 3))
    detail.yaxis.set_major_formatter(FormatStrFormatter(f"%.{digits}f"))
    detail.tick_params(axis="both", labelsize=7.2, length=2.0, width=.55, pad=2.0)
    detail.set_title("10-day detail", fontsize=7.8, pad=4.0)
    detail.grid(False)
    for spine in detail.spines.values():
        spine.set_linewidth(.60)
        spine.set_edgecolor("#777777")
    # The connector identifies the corresponding endpoint region in the
    # parent plot. No main-plot rectangle falsely suggests a wider y range.
    connector = ConnectionPatch(xyA=(10, (lo + hi) / 2), coordsA=ax.transData,
                               xyB=(1, 1), coordsB=detail.transAxes,
                               color="#777777", linewidth=.55, linestyle=(0, (2, 2)),
                               clip_on=False, zorder=1)
    ax.add_artist(connector)
    return detail, records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manuscript-root", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--qa-dir", type=Path)
    args = parser.parse_args()
    root = args.manuscript_root.resolve()
    source = args.data or root / "derived/grid_means_including_seedscore_means.csv"
    output = args.output_dir or root / "figures"
    qa = args.qa_dir or output / "qa/Figure2"
    output.mkdir(parents=True, exist_ok=True)
    qa.mkdir(parents=True, exist_ok=True)
    data, checks = load_scores(source)
    data.to_csv(qa / "Figure2_source_data.csv", index=False, float_format="%.17g")

    # Contract: retained 2x2 quantitative grid; rows are evaluation periods,
    # columns are stratification and barrier-layer error. All 100 original
    # values and fixed axis ranges are retained. This is style-only inheritance.
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.3, "axes.labelsize": 9.5, "axes.titlesize": 9.4,
        "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 9.0,
        "axes.linewidth": 0.65, "axes.edgecolor": "#333333", "axes.grid": False,
        "axes.spines.top": True, "axes.spines.right": True,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 300, "savefig.transparent": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "mathtext.fontset": "dejavusans", "path.simplify": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.05, 5.3))
    fig.subplots_adjust(left=0.105, right=0.975, top=0.94, bottom=0.155, wspace=0.285, hspace=0.43)
    plotted = []
    inset_axes = []
    inset_records = []
    for row, (period, title) in enumerate(PERIODS):
        for col, (metric, factor, label, limits, ticks) in enumerate([
            ("N2_MAE", 1e5, r"$N^2$ MAE ($10^{-5}$ s$^{-2}$)", (1.3, 4.0), np.arange(1.5, 4.01, 0.5)),
            ("blt_MAE", 1.0, "BLT MAE (m)", (3.5, 12.5), [4, 6, 8, 10, 12]),
        ]):
            ax = axes[row, col]
            for method, style in STYLES.items():
                part = data.loc[(data.period == period) & (data.method == method)].sort_values("lead")
                x = part.lead.to_numpy()
                y = part[metric].to_numpy() * factor
                # Straight segments connect only the five evaluated leads.
                line, = ax.plot(x, y, **style, solid_capstyle="round", dash_capstyle="butt")
                if not np.array_equal(line.get_xdata(), np.array(LEADS)):
                    raise AssertionError("A curve changed the evaluated lead support.")
                if not np.array_equal(line.get_ydata(), y):
                    raise AssertionError("A curve changed a source score.")
                plotted.extend({"panel": chr(97 + row * 2 + col), "period": period, "method": method,
                                "metric": metric, "lead": int(a), "raw_value": float(b),
                                "displayed_value": float(c)} for a, b, c in zip(x, part[metric], y))
            ax.set(xlim=(0.55, 10.45), ylim=limits, xticks=LEADS, yticks=ticks,
                   xlabel="Forecast lead (days)", ylabel=label)
            ax.set_title(title, pad=7.0)
            ax.annotate(chr(97 + row * 2 + col), xy=(0, 1), xycoords="axes fraction",
                        xytext=(-14, 5.5), textcoords="offset points", fontsize=10,
                        fontweight="bold", ha="left", va="bottom", annotation_clip=False)
            ax.grid(False, which="both")
            ax.minorticks_off()
            detail, records = endpoint_detail(ax, data.loc[data.period == period], metric, factor,
                                               chr(97 + row * 2 + col))
            inset_axes.append(detail)
            inset_records.extend(records)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.54, 0.025),
                        ncol=5, frameon=False, handlelength=2.3, handletextpad=0.5,
                        columnspacing=1.25, borderaxespad=0.0)
    fig.canvas.draw()
    alignment = require_matplotlib_panel_alignment(
        fig, json_out=qa / "Figure2.alignment.json", overlay_svg=qa / "Figure2.alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True,
        axes=axes.ravel().tolist(), exclude_axes=inset_axes,
    )
    fig.savefig(output / "Figure2.pdf", dpi=300, facecolor="white",
                metadata={"Title": "Figure 2. Forecast accuracy against GLORYS"})
    fig.savefig(output / "Figure2.svg", dpi=300, facecolor="white")
    fig.savefig(output / "Figure2.png", dpi=300, facecolor="white")
    pd.DataFrame(plotted).to_csv(qa / "Figure2_plotted_values.csv", index=False, float_format="%.17g")
    pd.DataFrame(inset_records).to_csv(qa / "Figure2_inset_values.csv", index=False, float_format="%.17g")
    checks.update({
        "reference_style_url": REFERENCE_URL, "reuse_level": "style-only inheritance",
        "contract": "Structural correction improves stratification across leads and barrier-layer accuracy at medium range, with the one-day exception retained.",
        "layout": "2 rows x 2 columns; unchanged period/metric assignment and original physical dimensions",
        "size_inches": list(fig.get_size_inches()), "export_dpi": 300,
        "vector_text_and_lines": True, "grid": "none", "axis_frame": "four spines",
        "palette_and_lines": {k: {a: v for a, v in s.items() if a != "zorder"} for k, s in STYLES.items()},
        "all_source_scores_retained": len(plotted) == 100,
        "insets": {"count": 4, "type": "Magnified measured day-10 endpoints",
                   "N2_methods": ["joint_reference", "mixing_full"],
                   "BLT_methods": ["raw", "joint_reference", "mixing_full", "unconstrained_seedmean"],
                   "number_of_endpoint_marks": len(inset_records),
                   "scales": "Independent labeled y scales in parent-panel units; x is method category, with every endpoint taken at lead 10 days",
                   "alignment_exemption": "Inset axes are intentionally internal and excluded from the main 2x2 plot-area alignment groups"},
        "alignment_status": alignment.get("status", alignment.get("summary")),
        "exports": {ext: {"file": f"Figure2.{ext}", "sha256": sha256(output / f"Figure2.{ext}")}
                    for ext in ["pdf", "svg", "png"]},
    })
    (qa / "Figure2_provenance.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plt.close(fig)
    print(json.dumps({"figure": "Figure2", "source_rows": len(data), "plotted_values": len(plotted),
                      "dpi": 300, "size_inches": checks["size_inches"],
                      "output": str(output / "Figure2.pdf")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
