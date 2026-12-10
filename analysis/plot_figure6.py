"""Compare postprocessing paths applied to one shared upstream forecast.

Figure contract: quantify whether profile-stability adjustments recover
barrier-layer accuracy alongside stratification accuracy. The two rows are
evaluation periods, and columns show N2 and BLT MAE reductions relative to the
same raw forecast. Six complementary paths are shown in the main figure.
Four single-variable paths remain in Tables S1--S4 and in the complete source
exports. Ratios use period-mean scores, not averages of per-date percentage
changes. No new inference is made.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_support import require_matplotlib_panel_alignment


PERIODS = [("test_seen", "2019\u20132020"), ("later_seen", "2021\u20132023")]
ALL_METHODS = ["joint_reference", "CT_full", "SA_full", "mixing_full", "CT_equal",
           "SA_equal", "mixing_equal", "smooth_equal", "unconstrained_seedmean", "physical_seedmean"]
METHODS = ["joint_reference", "mixing_full", "mixing_equal", "smooth_equal",
           "unconstrained_seedmean", "physical_seedmean"]
LABELS = ["Joint stabilization", "Full mixing", "Mixing, matched", "Smoothing, matched",
          "T/S-only correction", "Structural correction"]
COLORS = {m: "#9C9C9C" for m in METHODS}
COLORS.update({"joint_reference": "#8F80A7", "mixing_full": "#B7A06B",
               "unconstrained_seedmean": "#EA7187", "physical_seedmean": "#417FA7"})
MARKERS = {m: "o" for m in METHODS}
MARKERS.update({"joint_reference": "s", "mixing_full": "^", "physical_seedmean": "D"})
METRICS = [("N2_MAE", r"Reduction in $N^2$ MAE (%)", (-1., 31.), [0, 10, 20, 30]),
           ("blt_MAE", "Reduction in BLT MAE (%)", (-.5, 17.5), [0, 5, 10, 15])]
OMITTED_MAIN_PATHS = ["CT_full", "SA_full", "CT_equal", "SA_equal"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scores(path):
    original = pd.read_csv(path, float_precision="round_trip")
    selected = original.loc[
        original.period.isin([p for p, _ in PERIODS]) & original.method.isin(["raw", *ALL_METHODS]) &
        (original.lead == 5) & (original.region == "core") & (original.temperature_threshold_c == .2)
    ].copy()
    if len(selected) != 22 or selected.duplicated(["period", "method"]).any():
        raise ValueError("Expected two periods with ten correction paths and one shared raw forecast each.")
    if not np.isfinite(selected[["N2_MAE", "blt_MAE"]].to_numpy()).all():
        raise ValueError("All original scores must be finite.")
    rows = []
    for period, _ in PERIODS:
        group = selected.loc[selected.period == period].set_index("method")
        if set(group.index) != set(["raw", *ALL_METHODS]):
            raise ValueError("A correction path is missing.")
        for method in ALL_METHODS:
            for metric, *_ in METRICS:
                raw, corrected = float(group.loc["raw", metric]), float(group.loc[method, metric])
                if raw <= 0 or corrected < 0:
                    raise ValueError("Percentage reductions require positive baselines and nonnegative errors.")
                rows.append({"period": period, "method": method, "metric": metric, "lead_days": 5,
                             "raw_forecast_score": raw, "corrected_score": corrected,
                             "percent_reduction": 100. * (1. - corrected / raw)})
    return selected, pd.DataFrame(rows), {
        "source_sha256": sha256(path), "input_rows": len(original), "selected_rows": len(selected),
        "selection": "Core region; 0.2 deg C layer criterion; five-day lead; both evaluation periods; complete exports retain all ten postprocessing paths plus raw",
        "main_figure_selection": "Six paths with distinct roles: joint stabilization, full mixing, amplitude-matched mixing, amplitude-matched smoothing, state-only learning, and structural learning",
        "omitted_main_figure_paths": OMITTED_MAIN_PATHS,
        "omission_reason": "Single-variable paths diagnose the temperature/salinity update coordinate rather than a distinct main comparison of stability restoration, mixing, amplitude, smoothing, and learned objectives. Their results remain in Tables S1--S4 and in all source exports; no experiment or numerical result is deleted.",
        "before_after_counts": {"full_correction_paths": 10, "main_figure_paths": 6, "full_reductions": 40, "plotted_reductions": 24},
        "exclusions": "Persistence remains in the forecast-skill comparisons because it does not postprocess the shared raw forecast. Other leads, regions, thresholds and selection years are outside this figure's stated scope.",
        "comparison_unit": "Postprocessing of the same frozen upstream forecast; not separate numerical forecasting systems",
        "reference": "Same-period raw forecast for the corresponding metric",
        "calculation": "100 * (1 - corrected period-mean score / raw period-mean score)",
        "number_of_plotted_reductions": 24, "source_metric_values": 44,
        "aggregation": "Existing daily score means; learned-corrector scores additionally average three seed scores",
        "uncertainty_exemption": "Descriptive normalized mean-score comparison. Mean-only inputs do not supply confidence intervals, so none are inferred.",
        "matched_scope": "Per-column increment-amplitude matching to joint stabilization among profile controls where attainable; learned correctors retain their own bounds",
        "new_model_runs": False, "new_hypothesis_tests": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manuscript-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--qa-dir", type=Path)
    args = parser.parse_args()
    root = args.manuscript_root.resolve()
    output = args.output_dir or root/"figures"
    qa = args.qa_dir or root/"figure_sources/Figure6"
    output.mkdir(parents=True, exist_ok=True)
    qa.mkdir(parents=True, exist_ok=True)
    selected, reductions, checks = load_scores(root/"derived/grid_means_including_seedscore_means.csv")
    selected.to_csv(qa/"Figure6_source_data.csv", index=False, float_format="%.17g")
    reductions.to_csv(qa/"Figure6_error_reductions.csv", index=False, float_format="%.17g")
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5, "axes.labelsize": 9.5, "axes.titlesize": 10.,
        "xtick.labelsize": 9., "ytick.labelsize": 9., "axes.linewidth": .65,
        "axes.edgecolor": "#444444", "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.grid": False, "xtick.direction": "out",
        "ytick.direction": "out", "xtick.major.size": 3, "xtick.major.width": .6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 300, "savefig.transparent": False, "figure.facecolor": "white",
        "axes.facecolor": "white", "mathtext.fontset": "dejavusans", "path.simplify": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.05, 4.6))
    fig.subplots_adjust(left=.285, right=.985, bottom=.12, top=.94, wspace=.29, hspace=.53)
    plotted = []
    for row, (period, _) in enumerate(PERIODS):
        for col, (metric, xlabel, limits, ticks) in enumerate(METRICS):
            ax = axes[row, col]
            ax.axhspan(3.6, 5.55, facecolor="#F0F5F8", edgecolor="none", zorder=0)
            for y in [1.5, 3.5]:
                ax.axhline(y, color="#DDE2E6", linewidth=.55, zorder=0)
            ax.axvline(0, color="#777777", linewidth=.75, linestyle=(0, (3, 2)), zorder=1)
            q = reductions.loc[(reductions.period == period) & (reductions.metric == metric)].set_index("method")
            for y, method in enumerate(METHODS):
                value = float(q.loc[method, "percent_reduction"])
                if not limits[0] <= value <= limits[1]:
                    raise ValueError("A correction result would be clipped by the declared scale.")
                ax.plot([0, value], [y, y], color=COLORS[method], linewidth=1.3, alpha=.7, zorder=2)
                point, = ax.plot([value], [y], color=COLORS[method], marker=MARKERS[method],
                                markersize=5., markeredgecolor="white", markeredgewidth=.35,
                                linestyle="none", zorder=3)
                assert float(point.get_xdata()[0]) == value
                ax.annotate(f"{value:.2f}", xy=(value, y), xytext=(5.2, 0),
                            textcoords="offset points", ha="left", va="center", fontsize=8.5, color="#333333")
                plotted.append({"panel": chr(97+row*2+col), "period": period, "method": method,
                                "metric": metric, "percent_reduction": value})
            ax.set(xlim=limits, ylim=(5.55, -.55), xticks=ticks, yticks=range(6),
                   yticklabels=LABELS, xlabel=xlabel)
            ax.tick_params(axis="y", length=0, pad=6, labelleft=(col == 0))
            ax.tick_params(axis="x", pad=4)
            ax.minorticks_off()
            ax.annotate(chr(97+row*2+col), xy=(0, 1), xycoords="axes fraction", xytext=(-10, 4.5),
                        textcoords="offset points", ha="left", va="bottom", fontsize=10.,
                        fontweight="bold", annotation_clip=False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label_left = min(t.get_window_extent(renderer).x0 for ax in axes[:, 0]
                     for t in ax.get_yticklabels() if t.get_visible())
    year_labels = []
    year_gaps = []
    for row, (_, label) in enumerate(PERIODS):
        bounds = axes[row, 0].get_position()
        year = fig.text(.05, (bounds.y0+bounds.y1)/2, label, rotation=90, rotation_mode="anchor",
                        fontsize=10., fontweight="medium", ha="center", va="center")
        fig.canvas.draw()
        box = year.get_window_extent(fig.canvas.get_renderer())
        target_right = label_left - 9.*fig.dpi/72.
        year.set_x(year.get_position()[0] + (target_right-box.x1)/fig.bbox.width)
        year_labels.append(year)
    fig.canvas.draw()
    for year in year_labels:
        box = year.get_window_extent(fig.canvas.get_renderer())
        gap = (label_left-box.x1)*72./fig.dpi
        assert abs(gap-9.) < .01 and box.x0 >= 0
        year_gaps.append(gap)
    assert all(not ax.get_title() for ax in axes.ravel())
    require_matplotlib_panel_alignment(fig, json_out=qa/"Figure6.alignment.json",
        overlay_svg=qa/"Figure6.alignment.svg", tolerance_pt=1.5, gutter_tolerance_pt=1.5,
        require_panel_labels=True, strict=True, axes=axes.ravel().tolist())
    fig.savefig(output/"Figure6.pdf", dpi=300, facecolor="white",
                metadata={"Title": "Figure 6. Static-stability postprocessing and forecast error reductions"})
    fig.savefig(output/"Figure6.svg", dpi=300, facecolor="white")
    fig.savefig(output/"Figure6.png", dpi=300, facecolor="white")
    plt.close(fig)
    assert len(plotted) == 24 and set(p["method"] for p in plotted) == set(METHODS)
    pd.DataFrame(plotted).to_csv(qa/"Figure6_plotted_values.csv", index=False, float_format="%.17g")
    checks.update({"width_in": 7.05, "height_in": 4.6, "dpi": 300, "method_colors": COLORS,
                   "full_40_reductions_preserved": True, "all_24_plotted_reductions_verified": True,
                   "year_label_to_method_label_gap_pt": year_gaps,
                   "visible_figure_title": False, "visible_panel_titles": False,
                   "pdf_sha256": sha256(output/"Figure6.pdf")})
    (qa/"Figure6.data_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"output_pdf": str(output/"Figure6.pdf"), "source_rows": len(selected),
                      "main_figure_paths_per_period": 6, "reductions_plotted": len(plotted)}, indent=2))


if __name__ == "__main__":
    main()
