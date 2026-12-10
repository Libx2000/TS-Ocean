"""Replot the existing five-day stratification diagnostics.

Figure contract
---------------
Question: Where does stratification accuracy improve, and how do temperature,
salinity, and their error cross moment combine in the upper-ocean MSE change?
Claim: The main improvements occur in the upper 50 m; deeper diagnosed
inversions respond differently. The cross term supplies the largest part of
the upper-50-m MSE reduction in both periods.
Panels a,d: categorical depth-band point comparisons of N2 MAE.
Panels b,e: positive instability percentages on a logarithmic x axis, including
the existing GLORYS reference. Panels c,f: additive MSE-reduction waterfalls.
Archetype: quantitative grid with complementary depth, stability, and algebraic
decomposition diagnostics. Preserve every original value and the 2x3 layout.
Export: vector PDF/SVG plus 300 dpi PNG and traceable source/geometry records.

This is a descriptive change of display. It adds no seed uncertainty, model
run, hypothesis test, loss-term ablation, or causal attribution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

from plot_support import require_matplotlib_panel_alignment


PERIODS = [("test_seen", "2019\u20132020"), ("later_seen", "2021\u20132023")]
METHODS = ["raw", "unconstrained_seedmean", "physical_seedmean"]
REFERENCE = "glorys_reference"
COLORS = {"raw": "#9C9C9C", "unconstrained_seedmean": "#EA7187", "physical_seedmean": "#417FA7"}
LABELS = {"raw": "Raw forecast", "unconstrained_seedmean": "T/S-only", "physical_seedmean": "Structural"}
MARKERS = {"raw": "o", "unconstrained_seedmean": "s", "physical_seedmean": "D"}
BANDS = [(0, 50), (50, 200), (200, 500)]
BAND_LABELS = ["0\u201350", "50\u2013200", "200\u2013500"]
COMPONENTS = ["temperature", "salinity", "cross"]
TERM_COLORS = ["#C69C60", "#6B9F9B", "#8F849F", "#35434D"]
STYLE_REFERENCES = [
    {"url": "https://www.nature.com/articles/s41558-020-00918-2/figures/2", "role": "Organize stratification comparisons vertically by depth"},
    {"url": "https://www.nature.com/articles/s43247-025-02027-4/figures/2", "role": "Compare ocean error diagnostics with a shared depth direction"},
    {"url": "https://www.nature.com/articles/s41467-024-54100-9/figures/2", "role": "Show an additive decomposition by cumulative steps, using only visual form"},
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(diagnostics_path: Path, decomposition_path: Path):
    diagnostics = pd.read_csv(diagnostics_path, float_precision="round_trip")
    reduction = pd.read_csv(decomposition_path, float_precision="round_trip")
    needed = {"period", "lead", "method", "depth_low_m", "depth_high_m", "background_regime",
              "negative_threshold_s2", "N2_MAE", "negative_pair_fraction", "N2_T_error_MSE",
              "N2_S_error_MSE", "N2_component_error_cross_moment"}
    if not needed.issubset(diagnostics):
        raise ValueError(f"Missing diagnostic fields: {sorted(needed.difference(diagnostics))}")
    selected = diagnostics.loc[
        diagnostics.period.isin([p for p, _ in PERIODS]) & (diagnostics.lead == 5) &
        (diagnostics.background_regime == "all") & (diagnostics.negative_threshold_s2 == 1e-7) &
        diagnostics.method.isin(METHODS + [REFERENCE])
    ].copy()
    keys = ["period", "method", "depth_low_m", "depth_high_m"]
    if len(selected) != 24 or selected.duplicated(keys).any():
        raise ValueError("Expected 24 unique period/method/depth-band rows.")
    for period, _ in PERIODS:
        for method in METHODS + [REFERENCE]:
            q = selected.loc[(selected.period == period) & (selected.method == method)]
            if set(zip(q.depth_low_m, q.depth_high_m)) != set(BANDS):
                raise ValueError("The original three pair-midpoint depth bands must be present.")
    if not np.isfinite(selected.negative_pair_fraction).all():
        raise ValueError("Missing instability fractions cannot be plotted.")
    if not ((selected.negative_pair_fraction > 0) & (selected.negative_pair_fraction <= 1)).all():
        raise ValueError("The logarithmic display requires all true fractions to be in (0, 1]. No floor is substituted.")
    method_rows = selected.loc[selected.method.isin(METHODS)]
    if not np.isfinite(method_rows.N2_MAE).all() or (method_rows.N2_MAE < 0).any():
        raise ValueError("All 18 original N2 MAEs must be finite and nonnegative.")
    selected_reduction = reduction.loc[reduction.period.isin([p for p, _ in PERIODS])].copy()
    if len(selected_reduction) != 2 or selected_reduction.duplicated("period").any():
        raise ValueError("Expected exactly one existing decomposition per period.")
    identity_checks = {}
    for period, _ in PERIODS:
        upper = selected.loc[(selected.period == period) & (selected.depth_low_m == 0)].set_index("method")
        before, after = upper.loc["unconstrained_seedmean"], upper.loc["physical_seedmean"]
        computed = {
            "temperature": before.N2_T_error_MSE - after.N2_T_error_MSE,
            "salinity": before.N2_S_error_MSE - after.N2_S_error_MSE,
            "cross": 2 * (before.N2_component_error_cross_moment - after.N2_component_error_cross_moment),
        }
        r = selected_reduction.loc[selected_reduction.period == period].iloc[0]
        for component, value in computed.items():
            identity_checks[f"{period}_{component}"] = bool(np.isclose(value, r[component], rtol=1e-12, atol=1e-21))
        before_total = before.N2_T_error_MSE + before.N2_S_error_MSE + 2 * before.N2_component_error_cross_moment
        after_total = after.N2_T_error_MSE + after.N2_S_error_MSE + 2 * after.N2_component_error_cross_moment
        identity_checks[f"{period}_sum_to_total"] = bool(np.isclose(sum(computed.values()), r.total_reduction, rtol=1e-12, atol=1e-21))
        identity_checks[f"{period}_difference_of_MSE"] = bool(np.isclose(before_total - after_total, r.total_reduction, rtol=1e-12, atol=1e-21))
        identity_checks[f"{period}_baseline"] = bool(np.isclose(before_total, r.state_only_N2_MSE, rtol=1e-12, atol=1e-21))
        identity_checks[f"{period}_corrected"] = bool(np.isclose(after_total, r.structural_N2_MSE, rtol=1e-12, atol=1e-21))
    if not all(identity_checks.values()):
        raise ValueError(f"The existing MSE decomposition failed verification: {identity_checks}")
    checks = {
        "input_diagnostic_rows": len(diagnostics), "selected_diagnostic_rows": len(selected),
        "input_reduction_rows": len(reduction), "selected_reduction_rows": len(selected_reduction),
        "selection": "The original two periods, five-day lead, all background regimes combined, 1e-7 s^-2 instability cutoff, three methods and GLORYS reference",
        "depth_bands_m": BANDS, "depth_display": "Categorical bands, not a continuous profile and not interpolated depths",
        "expected_original_values": {"N2_MAE": 18, "negative_pair_percentage": 18, "GLORYS_reference_percentage": 6, "MSE_reduction_components_and_totals": 8},
        "source_hashes": {diagnostics_path.name: sha256(diagnostics_path), decomposition_path.name: sha256(decomposition_path)},
        "identity_checks": identity_checks,
        "positive_fraction_min": float(selected.negative_pair_fraction.min()),
        "positive_fraction_max": float(selected.negative_pair_fraction.max()),
        "log_scale": "True positive percentages; no clipping, replacement, pseudocount or floor",
        "aggregation": "The unchanged existing three-corrector-seed score/moment means; raw and GLORYS retain their original summaries",
        "uncertainty_exemption": "This descriptive redraw uses the same mean-only summaries as the original figure. It infers no seed spread, bootstrap interval, or significance label.",
        "decomposition_meaning": "Additive algebraic decomposition of state-only minus structural N2 error MSE over common upper-50-m pairs. Cross contribution includes factor two. Not causal attribution, loss ablation, or a decomposition of MAE.",
        "new_model_runs": False, "new_hypothesis_tests": False, "style_references": STYLE_REFERENCES,
    }
    return selected, selected_reduction, checks


def depth_background(ax):
    for j in (0, 2):
        ax.axhspan(j - .43, j + .43, facecolor="#F3F6F8", edgecolor="none", zorder=0)
    ax.set(ylim=(2.48, -.48), yticks=np.arange(3), yticklabels=BAND_LABELS)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.grid(axis="x", color="#E4E8EC", linewidth=.5, zorder=1)
    ax.minorticks_off()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manuscript-root", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--decomposition", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--qa-dir", type=Path)
    args = parser.parse_args()
    root = args.manuscript_root.resolve()
    diagnostics_path = args.diagnostics or root / "derived/diagnostics_including_seedscore_means.csv"
    reduction_path = args.decomposition or root / "derived/upper50_error_reduction.csv"
    output = args.output_dir or root / "figures"
    qa = args.qa_dir or root / "figure_sources/Figure5"
    output.mkdir(parents=True, exist_ok=True)
    qa.mkdir(parents=True, exist_ok=True)
    diagnostics, reduction, checks = load_data(diagnostics_path, reduction_path)
    diagnostics.to_csv(qa / "Figure5_diagnostic_source_data.csv", index=False, float_format="%.17g")
    reduction.to_csv(qa / "Figure5_decomposition_source_data.csv", index=False, float_format="%.17g")

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5, "axes.labelsize": 9.5, "axes.titlesize": 9.6,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.6,
        "axes.linewidth": .65, "axes.edgecolor": "#444444", "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True, "axes.grid": False,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3.,
        "ytick.major.size": 3., "xtick.major.width": .6, "ytick.major.width": .6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
        "savefig.transparent": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "mathtext.fontset": "dejavusans", "path.simplify": False,
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 5.25))
    fig.subplots_adjust(left=.135, right=.985, bottom=.15, top=.84, wspace=.59, hspace=.66)
    plotted = []
    cumulative_records = []
    offsets = [-.18, 0., .18]
    for row, (period, _) in enumerate(PERIODS):
        period_data = diagnostics.loc[diagnostics.period == period]
        for col in (0, 1):
            ax = axes[row, col]
            depth_background(ax)
            metric = "N2_MAE" if col == 0 else "negative_pair_fraction"
            scale = 1e5 if col == 0 else 100.
            for method, offset in zip(METHODS, offsets):
                q = period_data.loc[period_data.method == method].sort_values("depth_low_m")
                x = q[metric].to_numpy() * scale
                limits = (0., 4.5) if col == 0 else (1e-4, 50.)
                if ((x < limits[0]) | (x > limits[1])).any():
                    raise ValueError("A source score would fall outside the declared horizontal range.")
                points = ax.scatter(x, np.arange(3) + offset, s=25, marker=MARKERS[method],
                                    facecolor=COLORS[method], edgecolor="white", linewidth=.35,
                                    zorder=4, label=LABELS[method])
                if not np.array_equal(np.asarray(points.get_offsets())[:, 0], x):
                    raise AssertionError("A displayed point differs from its original score.")
                for band, raw, value in zip(BANDS, q[metric], x):
                    plotted.append({"panel": chr(97 + row*3 + col), "period": period, "method": method,
                                    "depth_low_m": band[0], "depth_high_m": band[1], "metric": metric,
                                    "raw_value": float(raw), "displayed_value": float(value), "scale_factor": scale})
            if col == 0:
                ax.set(xlim=(0, 4.5), xticks=[0, 1, 2, 3, 4], ylabel="Depth band (m)",
                       xlabel=r"$N^2$ MAE" + "\n" + r"($10^{-5}$ s$^{-2}$)")
            else:
                q = period_data.loc[period_data.method == REFERENCE].sort_values("depth_low_m")
                values = q.negative_pair_fraction.to_numpy() * 100.
                if ((values < 1e-4) | (values > 50.)).any():
                    raise ValueError("A GLORYS reference would be clipped by the logarithmic axis.")
                ax.scatter(values, np.arange(3) + .34, color="#222222", marker="|", s=36,
                           linewidth=1.15, zorder=5, label="GLORYS reference")
                for band, raw, value in zip(BANDS, q.negative_pair_fraction, values):
                    plotted.append({"panel": chr(97 + row*3 + col), "period": period, "method": REFERENCE,
                                    "depth_low_m": band[0], "depth_high_m": band[1], "metric": metric,
                                    "raw_value": float(raw), "displayed_value": float(value), "scale_factor": 100.})
                ax.set_xscale("log")
                ax.set(xlim=(1e-4, 50), xticks=[1e-4, 1e-2, 1, 10],
                       xticklabels=["0.0001", "0.01", "1", "10"], xlabel="Unstable pairs (%)\n(log scale)")
                ax.xaxis.set_minor_locator(NullLocator())
            ax.tick_params(axis="x", pad=4)

        ax = axes[row, 2]
        r = reduction.loc[reduction.period == period].iloc[0]
        deltas = r[COMPONENTS].to_numpy(dtype=float) * 1e9
        total = float(r.total_reduction * 1e9)
        cumulative = 0.
        width = .62
        for j, delta in enumerate(deltas):
            start, end = cumulative, cumulative + delta
            ax.bar(j, abs(delta), bottom=min(start, end), width=width, color=TERM_COLORS[j],
                   edgecolor="white", linewidth=.5, zorder=3)
            ax.plot([j+width/2, j+1-width/2], [end, end], color="#8B939B", linewidth=.7, zorder=2)
            ax.annotate(f"{delta:.2f}", xy=(j, max(start, end)), xytext=(0, 4.5),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8.3, color="#333333")
            cumulative_records.append({"period": period, "component": COMPONENTS[j],
                                       "cumulative_before_display_units": float(start),
                                       "increment_display_units": float(delta),
                                       "cumulative_after_display_units": float(end)})
            plotted.append({"panel": chr(99 + row*3), "period": period, "method": "state_only_minus_structural",
                            "depth_low_m": 0, "depth_high_m": 50, "metric": COMPONENTS[j],
                            "raw_value": float(r[COMPONENTS[j]]), "displayed_value": float(delta), "scale_factor": 1e9})
            cumulative = end
        if not np.isclose(cumulative, total, rtol=1e-12, atol=1e-12):
            raise AssertionError("Waterfall increments do not close to the existing total MSE reduction.")
        ax.bar(3, total, width=width, color=TERM_COLORS[3], edgecolor="white", linewidth=.5, zorder=3)
        ax.annotate(f"{total:.2f}", xy=(3, total), xytext=(0, 4.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.3, color="#333333")
        plotted.append({"panel": chr(99 + row*3), "period": period, "method": "state_only_minus_structural",
                        "depth_low_m": 0, "depth_high_m": 50, "metric": "total_reduction",
                        "raw_value": float(r.total_reduction), "displayed_value": total, "scale_factor": 1e9})
        ax.set(xlim=(-.45, 3.45), ylim=(0, 3.35), xticks=range(4),
               xticklabels=["Temp.\nterm", "Salinity\nterm", "Cross\nterm", "Total"],
               yticks=[0, 1, 2, 3], ylabel=r"$N^2$ MSE reduction" + "\n" + r"($10^{-9}$ s$^{-4}$)")
        ax.tick_params(axis="x", labelsize=8.2, pad=5)
        # Reference lines at 1 and 2 avoid crossing the top increment labels.
        # The tick at 3 remains; no data or axis range is changed to clear text.
        ax.grid(False)
        for level in (1, 2):
            ax.axhline(level, color="#E4E8EC", linewidth=.5, zorder=0)
        for col in range(3):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(["Stratification error", "Static instability", "Error decomposition"][col], pad=11.)
            ax.annotate(chr(97+row*3+col), xy=(0, 1), xycoords="axes fraction", xytext=(-10, 4.5),
                        textcoords="offset points", ha="left", va="bottom", fontsize=10.,
                        fontweight="bold", annotation_clip=False)
    for row, (_, label) in enumerate(PERIODS):
        bounds = axes[row, 0].get_position()
        fig.text(.018, (bounds.y0+bounds.y1)/2, label, rotation=90, rotation_mode="anchor",
                 ha="center", va="center", fontsize=10., fontweight="medium")
    handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], linestyle="none", markersize=5,
                      markeredgecolor="white", markeredgewidth=.35, label=LABELS[m]) for m in METHODS]
    handles.append(Line2D([], [], color="#222222", marker="|", linestyle="none", markersize=7,
                          markeredgewidth=1.15, label="GLORYS reference"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .985), ncol=4,
               frameon=False, handlelength=1.3, handletextpad=.35, columnspacing=1.2, borderaxespad=0.)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig, json_out=qa/"Figure5.alignment.json", overlay_svg=qa/"Figure5.alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True,
        axes=axes.ravel().tolist(),
    )
    fig.savefig(output/"Figure5.pdf", dpi=300, facecolor="white",
                metadata={"Title": "Figure 5. Five-day stratification diagnostics and MSE error decomposition"})
    fig.savefig(output/"Figure5.svg", dpi=300, facecolor="white")
    fig.savefig(output/"Figure5.png", dpi=300, facecolor="white")
    plt.close(fig)
    if len(plotted) != 50:
        raise AssertionError("The original 50 scientific values were not all preserved.")
    pd.DataFrame(plotted).to_csv(qa/"Figure5_plotted_values.csv", index=False, float_format="%.17g")
    pd.DataFrame(cumulative_records).to_csv(qa/"Figure5_waterfall_geometry.csv", index=False, float_format="%.17g")
    checks.update({"all_original_values_preserved": True, "verified_original_value_count": len(plotted),
                   "width_in": 7.05, "height_in": 5.25, "dpi": 300, "method_colors": COLORS,
                   "pdf_sha256": sha256(output/"Figure5.pdf"), "waterfall_closure": True})
    (qa/"Figure5.data_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"output_pdf": str(output/"Figure5.pdf"), "values_preserved": len(plotted),
                      "log_scale_true_positive_percentages": True, "MSE_identity_verified": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
