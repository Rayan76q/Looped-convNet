"""Pure OO Matplotlib PNG renderers for Sweep curves, Probes, and paired error grids."""

from __future__ import annotations

import io
import math
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from looped_convnext.probes import PerImagePrediction, ProbeResult

if TYPE_CHECKING:
    from looped_convnext.analysis import (
        AccuracyMetric,
        AnalysisReport,
        ArmSampleSummary,
        PairedMcNemarComparison,
    )

# Okabe-Ito colorblind-safe palette keyed by Arm name.
_ARM_COLORS: dict[str, str] = {
    "Distinct": "#0072B2",
    "Looped": "#D55E00",
    "Looped-SpatialUntied": "#009E73",
    "Narrow": "#CC79A7",
    "Short": "#E69F00",
}
_ARM_MARKERS: dict[str, str] = {
    "Distinct": "o",
    "Looped": "s",
    "Looped-SpatialUntied": "^",
    "Narrow": "D",
    "Short": "v",
}
_LINE_STYLES: tuple[str, ...] = ("-", "--", "-.", ":")
_FALLBACK_COLORS: tuple[str, ...] = ("#56B4E9", "#000000", "#F0E442", "#999999")
_PNG_DPI = 150


def _arm_color(arm: str, idx: int) -> str:
    return _ARM_COLORS.get(arm, _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)])


def _arm_marker(arm: str) -> str:
    return _ARM_MARKERS.get(arm, "o")


def _render_figure_bytes(fig: Figure) -> bytes:
    FigureCanvasAgg(fig)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=_PNG_DPI, bbox_inches="tight")
    return buffer.getvalue()


def _render_sample_size_curves(
    arm_summaries: Sequence[ArmSampleSummary],
    *,
    dataset: str,
    metric: AccuracyMetric,
    confidence_level: float,
) -> bytes:
    fig = Figure(figsize=(11.0, 4.6))
    ax_acc = fig.add_subplot(1, 2, 1)
    ax_delta = fig.add_subplot(1, 2, 2)

    by_arm: dict[str, list[ArmSampleSummary]] = defaultdict(list)
    for row in arm_summaries:
        by_arm[row.arm].append(row)

    all_sizes = sorted({row.sample_size for row in arm_summaries})
    use_log_x = len(all_sizes) >= 2 and (all_sizes[-1] / max(all_sizes[0], 1)) >= 4.0
    pct = int(round(confidence_level * 100))
    plotted_delta = False

    for idx, arm in enumerate(sorted(by_arm)):
        entries = sorted(by_arm[arm], key=lambda r: r.sample_size)
        xs = np.array([r.sample_size for r in entries], dtype=np.float64)
        ys = np.array([r.mean_acc_pp for r in entries], dtype=np.float64)
        color = _arm_color(arm, idx)
        marker = _arm_marker(arm)
        ax_acc.plot(xs, ys, label=arm, color=color, marker=marker, linewidth=1.8)

        for row in entries:
            if row.ci_low_pp is not None and row.ci_high_pp is not None:
                ax_acc.errorbar(
                    [float(row.sample_size)],
                    [row.mean_acc_pp],
                    yerr=[[row.mean_acc_pp - row.ci_low_pp], [row.ci_high_pp - row.mean_acc_pp]],
                    color=color,
                    capsize=3.0,
                    fmt="none",
                    linewidth=1.3,
                )

        delta_entries = [r for r in entries if r.delta_vs_distinct is not None]
        if delta_entries:
            plotted_delta = True
            d_xs = np.array([r.sample_size for r in delta_entries], dtype=np.float64)
            d_ys_list: list[float] = []
            d_low_list: list[float] = []
            d_high_list: list[float] = []
            for row in delta_entries:
                delta = row.delta_vs_distinct
                if delta is None:
                    continue
                d_ys_list.append(delta.mean_diff_pp)
                d_low_list.append(delta.mean_diff_pp - delta.ci_low_pp)
                d_high_list.append(delta.ci_high_pp - delta.mean_diff_pp)
            ax_delta.errorbar(
                d_xs,
                np.array(d_ys_list, dtype=np.float64),
                yerr=[
                    np.array(d_low_list, dtype=np.float64),
                    np.array(d_high_list, dtype=np.float64),
                ],
                label=f"{arm} - Distinct",
                color=color,
                marker=marker,
                capsize=3.0,
                linewidth=1.8,
            )

    if use_log_x:
        ax_acc.set_xscale("log")
    ax_acc.set_xticks(all_sizes)
    ax_acc.set_xticklabels([str(s) for s in all_sizes])
    ax_acc.set_xlabel("Sample Size (training images)")
    ax_acc.set_ylabel(f"Accuracy (%) [{metric}]")
    ax_acc.set_title(f"{dataset}: accuracy by Sample Size ({pct}% CI)")
    ax_acc.grid(True, linestyle="--", alpha=0.3)
    ax_acc.legend(fontsize=8, frameon=True)

    ax_delta.set_xlabel("Sample Size (training images)")
    ax_delta.set_ylabel("Paired difference vs Distinct (pp)")
    ax_delta.set_title(f"Paired Delta(N) vs Distinct ({pct}% CI)")
    ax_delta.grid(True, linestyle="--", alpha=0.3)
    if plotted_delta:
        ax_delta.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0, label="0.0 pp parity")
        if use_log_x:
            ax_delta.set_xscale("log")
        ax_delta.set_xticks(all_sizes)
        ax_delta.set_xticklabels([str(s) for s in all_sizes])
        ax_delta.legend(fontsize=8, frameon=True)
    else:
        ax_delta.text(
            0.5,
            0.5,
            "Fewer than 2 paired seeds for Delta(N) CI",
            ha="center",
            va="center",
            transform=ax_delta.transAxes,
        )

    fig.tight_layout()
    return _render_figure_bytes(fig)


def _render_probe_early_exit_and_cosine(probes: Sequence[ProbeResult]) -> bytes:
    fig = Figure(figsize=(11.0, 4.6))
    ax_exit = fig.add_subplot(1, 2, 1)
    ax_cos = fig.add_subplot(1, 2, 2)

    all_sizes = sorted({probe.sample_size for probe in probes})
    size_styles = {size: _LINE_STYLES[i % len(_LINE_STYLES)] for i, size in enumerate(all_sizes)}

    grouped: dict[tuple[str, int, int], list[ProbeResult]] = defaultdict(list)
    for probe in probes:
        grouped[(probe.arm, probe.sample_size, probe.trajectory.stage3_passes)].append(probe)

    plotted_exit = False
    plotted_cosine = False
    for idx, (arm, sample_size, _) in enumerate(sorted(grouped)):
        group = grouped[(arm, sample_size, _)]
        color = _arm_color(arm, idx)
        marker = _arm_marker(arm)
        style = size_styles[sample_size]
        seed_note = f", n={len(group)}" if len(group) > 1 else ""
        base_label = f"{arm} (N={sample_size}{seed_note})"

        exit_groups = [
            probe.trajectory.early_exit for probe in group if probe.trajectory.early_exit
        ]
        if exit_groups:
            plotted_exit = True
            pass_nums = [entry.pass_number for entry in exit_groups[0]]
            matrix = np.array(
                [[100.0 * entry.accuracy for entry in row] for row in exit_groups],
                dtype=np.float64,
            )
            mean_acc = np.mean(matrix, axis=0)
            ax_exit.plot(
                pass_nums,
                mean_acc,
                color=color,
                marker=marker,
                linestyle=style,
                label=base_label,
                linewidth=1.7,
            )
            if matrix.shape[0] >= 2:
                std_acc = np.std(matrix, axis=0, ddof=1)
                ax_exit.fill_between(
                    pass_nums,
                    mean_acc - std_acc,
                    mean_acc + std_acc,
                    color=color,
                    alpha=0.15,
                )

        cosine_groups = [
            probe.trajectory.consecutive_cosines
            for probe in group
            if probe.trajectory.consecutive_cosines
        ]
        if cosine_groups:
            plotted_cosine = True
            transitions = list(range(1, len(cosine_groups[0]) + 1))
            cos_matrix = np.array(cosine_groups, dtype=np.float64)
            mean_cos = np.mean(cos_matrix, axis=0)
            mean_str = math.fsum(p.trajectory.straightness for p in group) / float(len(group))
            ax_cos.plot(
                transitions,
                mean_cos,
                color=color,
                marker=marker,
                linestyle=style,
                label=f"{base_label}, str={mean_str:.2f}",
                linewidth=1.7,
            )
            if cos_matrix.shape[0] >= 2:
                std_cos = np.std(cos_matrix, axis=0, ddof=1)
                ax_cos.fill_between(
                    transitions,
                    mean_cos - std_cos,
                    mean_cos + std_cos,
                    color=color,
                    alpha=0.15,
                )

    ax_exit.set_xlabel("Pass number")
    ax_exit.set_ylabel("Frozen-head accuracy (%)")
    ax_exit.set_title("Probe early-exit accuracy across Passes")
    ax_exit.grid(True, linestyle="--", alpha=0.3)
    if plotted_exit:
        ax_exit.legend(fontsize=7, frameon=True)

    ax_cos.set_ylim(-1.05, 1.05)
    ax_cos.set_xlabel("Pass transition index")
    ax_cos.set_ylabel("cos(Delta x_t, Delta x_{t+1})")
    ax_cos.set_title("Consecutive Pass increment cosine")
    ax_cos.grid(True, linestyle="--", alpha=0.3)
    if plotted_cosine:
        ax_cos.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        ax_cos.legend(fontsize=7, frameon=True)
    else:
        ax_cos.text(
            0.5,
            0.5,
            "No multi-Pass trajectories available",
            ha="center",
            va="center",
            transform=ax_cos.transAxes,
        )

    fig.tight_layout()
    return _render_figure_bytes(fig)


def _reliability_points(
    predictions: Sequence[PerImagePrediction],
    num_bins: int,
) -> tuple[list[float], list[float]]:
    if not predictions or num_bins <= 0:
        return [], []
    confs = np.clip(
        np.array([row.calibrated_confidence for row in predictions], dtype=np.float64),
        0.0,
        1.0,
    )
    correct = np.array(
        [1.0 if row.predicted_label == row.true_label else 0.0 for row in predictions],
        dtype=np.float64,
    )
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    xs: list[float] = []
    ys: list[float] = []
    for bin_idx in range(num_bins):
        low = edges[bin_idx]
        high = edges[bin_idx + 1]
        mask = (
            (confs >= low) & (confs <= high)
            if bin_idx == 0
            else (confs > low) & (confs <= high)
        )
        if not np.any(mask):
            continue
        xs.append(float(np.mean(confs[mask])))
        ys.append(float(np.mean(correct[mask])))
    return xs, ys


def _render_probe_calibration_curves(probes: Sequence[ProbeResult]) -> bytes:
    fig = Figure(figsize=(11.0, 4.6))
    ax_rel = fig.add_subplot(1, 2, 1)
    ax_ece = fig.add_subplot(1, 2, 2)

    all_sizes = sorted({probe.sample_size for probe in probes})
    size_styles = {size: _LINE_STYLES[i % len(_LINE_STYLES)] for i, size in enumerate(all_sizes)}

    grouped: dict[tuple[str, int], list[ProbeResult]] = defaultdict(list)
    for probe in probes:
        grouped[(probe.arm, probe.sample_size)].append(probe)

    ax_rel.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#333333", label="Perfect")
    keys = sorted(grouped, key=lambda item: (item[1], item[0]))
    before_vals: list[float] = []
    after_vals: list[float] = []
    mean_temps: list[float] = []
    bar_labels: list[str] = []

    for idx, (arm, sample_size) in enumerate(keys):
        group = grouped[(arm, sample_size)]
        mean_t = math.fsum(p.calibration.fitted_temperature for p in group) / float(len(group))
        before_vals.append(
            math.fsum(p.calibration.target_ece_before for p in group) / float(len(group))
        )
        after_vals.append(
            math.fsum(p.calibration.target_ece_after for p in group) / float(len(group))
        )
        mean_temps.append(mean_t)
        bar_labels.append(f"{arm}\nN={sample_size}")

        combined_preds = [pred for probe in group for pred in probe.predictions]
        if combined_preds:
            xs, ys = _reliability_points(combined_preds, group[0].calibration.num_bins)
            if xs:
                ax_rel.plot(
                    xs,
                    ys,
                    color=_arm_color(arm, idx),
                    marker=_arm_marker(arm),
                    linestyle=size_styles[sample_size],
                    linewidth=1.6,
                    label=f"{arm} (N={sample_size}, T={mean_t:.2f})",
                )

    ax_rel.set_xlim(0.0, 1.0)
    ax_rel.set_ylim(0.0, 1.0)
    ax_rel.set_xlabel("Mean calibrated confidence")
    ax_rel.set_ylabel("Empirical accuracy")
    ax_rel.set_title("Reliability curves after temperature scaling")
    ax_rel.grid(True, linestyle="--", alpha=0.3)
    ax_rel.legend(fontsize=7, frameon=True)

    positions = np.arange(len(keys), dtype=np.float64)
    width = 0.36
    ax_ece.bar(positions - width / 2.0, before_vals, width=width, color="#E69F00", label="Before")
    ax_ece.bar(positions + width / 2.0, after_vals, width=width, color="#0072B2", label="After")
    for idx, mean_t in enumerate(mean_temps):
        top = max(before_vals[idx], after_vals[idx])
        ax_ece.text(
            positions[idx],
            top + 0.002,
            f"T={mean_t:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax_ece.set_xticks(positions)
    ax_ece.set_xticklabels(bar_labels, rotation=15, ha="right", fontsize=8)
    ax_ece.set_ylabel("Expected calibration error (ECE)")
    ax_ece.set_title("Target ECE before and after validation scaling")
    ax_ece.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax_ece.legend(fontsize=8, frameon=True)

    fig.tight_layout()
    return _render_figure_bytes(fig)


def _select_grid_comparisons(
    mcnemar_results: Sequence[PairedMcNemarComparison],
) -> list[PairedMcNemarComparison]:
    primary = [
        item for item in mcnemar_results if (item.arm_a, item.arm_b) == ("Looped", "Distinct")
    ]
    pool = primary if primary else list(mcnemar_results)
    selected_by_size: dict[int, PairedMcNemarComparison] = {}
    for item in pool:
        if item.sample_size not in selected_by_size:
            selected_by_size[item.sample_size] = item
    return [selected_by_size[size] for size in sorted(selected_by_size)[:4]]


def _render_probe_paired_error_grid(
    mcnemar_results: Sequence[PairedMcNemarComparison],
) -> bytes:
    selected = _select_grid_comparisons(mcnemar_results)
    n_rows = len(selected)
    fig = Figure(figsize=(10.5, max(3.8, 3.6 * n_rows)))

    for row_idx, item in enumerate(selected):
        ax_mat = fig.add_subplot(n_rows, 2, 2 * row_idx + 1)
        ax_cls = fig.add_subplot(n_rows, 2, 2 * row_idx + 2)
        res = item.result
        matrix = np.array(
            [
                [res.both_correct, res.a_only_correct],
                [res.b_only_correct, res.both_wrong],
            ],
            dtype=np.float64,
        )
        vmax = max(float(np.max(matrix)), 1.0)
        ax_mat.imshow(matrix, cmap="Blues", aspect="auto", vmin=0.0, vmax=vmax)
        labels = [
            [f"Both ok\n{res.both_correct}", f"{item.arm_a} only\n{res.a_only_correct}"],
            [f"{item.arm_b} only\n{res.b_only_correct}", f"Both err\n{res.both_wrong}"],
        ]
        for r_i in range(2):
            for c_i in range(2):
                pct = 100.0 * matrix[r_i, c_i] / float(max(res.total_images, 1))
                text_color = "white" if matrix[r_i, c_i] > 0.55 * vmax else "black"
                ax_mat.text(
                    c_i,
                    r_i,
                    f"{labels[r_i][c_i]}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                )
        ax_mat.set_xticks([0, 1])
        ax_mat.set_xticklabels([f"{item.arm_b} ok", f"{item.arm_b} err"])
        ax_mat.set_yticks([0, 1])
        ax_mat.set_yticklabels([f"{item.arm_a} ok", f"{item.arm_a} err"])
        ax_mat.set_title(
            f"N={item.sample_size}, seed {item.seed}: "
            f"{item.arm_a} vs {item.arm_b} (p={res.exact_p_value:.4g})"
        )

        discordance = res.per_class_discordance
        if discordance:
            classes = [entry.true_label for entry in discordance]
            a_only = [entry.a_only_correct for entry in discordance]
            b_only = [entry.b_only_correct for entry in discordance]
            xs = np.arange(len(classes), dtype=np.float64)
            width = 0.38
            ax_cls.bar(
                xs - width / 2.0,
                a_only,
                width=width,
                color="#D55E00",
                label=f"{item.arm_a} only",
            )
            ax_cls.bar(
                xs + width / 2.0,
                b_only,
                width=width,
                color="#0072B2",
                label=f"{item.arm_b} only",
            )
            ax_cls.set_xticks(xs)
            ax_cls.set_xticklabels([str(c) for c in classes])
            ax_cls.set_xlabel("True class label")
            ax_cls.set_ylabel("Discordant images")
            ax_cls.set_title(f"Per-class disagreement (N={item.sample_size})")
            ax_cls.grid(True, axis="y", linestyle="--", alpha=0.3)
            ax_cls.legend(fontsize=8, frameon=True)

    fig.tight_layout()
    return _render_figure_bytes(fig)


def render_analysis_figures(report: AnalysisReport) -> dict[str, bytes]:
    """Render defense-ready PNG figures for an AnalysisReport as raw PNG bytes."""
    figures: dict[str, bytes] = {}
    if report.arm_summaries:
        figures["sample_size_curves.png"] = _render_sample_size_curves(
            report.arm_summaries,
            dataset=report.dataset,
            metric=report.metric,
            confidence_level=report.confidence_level,
        )
    if any(probe.trajectory.early_exit for probe in report.merged.probes):
        figures["probe_early_exit_and_cosine.png"] = _render_probe_early_exit_and_cosine(
            report.merged.probes
        )
    if report.merged.probes:
        figures["probe_calibration_curves.png"] = _render_probe_calibration_curves(
            report.merged.probes
        )
    if report.mcnemar_results:
        figures["probe_paired_error_grid.png"] = _render_probe_paired_error_grid(
            report.mcnemar_results
        )
    return figures
