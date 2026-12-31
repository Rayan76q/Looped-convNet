"""Defense-ready CSV tables, Markdown report, and OO Matplotlib figures."""

from __future__ import annotations

import csv
import io
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from looped_convnext.analysis import _write_bytes_atomic
from looped_convnext.probes import PerImagePrediction, ProbeResult

if TYPE_CHECKING:
    from looped_convnext.analysis import (
        AccuracyMetric,
        ArmSampleSummary,
        HypothesisVerdict,
        MergedShardDataset,
        PairedMcNemarComparison,
    )
    from looped_convnext.types import RunMode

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


def _write_csv_atomic(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, Any]],
) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    _write_bytes_atomic(path, buffer.getvalue().encode("utf-8"))


def _fmt_opt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def _write_summary_csv(
    path: Path,
    arm_summaries: Sequence[ArmSampleSummary],
) -> None:
    fieldnames = (
        "arm",
        "sample_size",
        "n_seeds",
        "seeds",
        "param_count",
        "flops_per_image",
        "mean_acc_pp",
        "std_acc_pp",
        "ci_low_pp",
        "ci_high_pp",
        "delta_vs_distinct_mean_pp",
        "delta_vs_distinct_ci_low_pp",
        "delta_vs_distinct_ci_high_pp",
        "mean_loss",
        "mean_wall_seconds",
    )
    rows: list[dict[str, Any]] = []
    for row in arm_summaries:
        delta = row.delta_vs_distinct
        rows.append(
            {
                "arm": row.arm,
                "sample_size": row.sample_size,
                "n_seeds": row.n_seeds,
                "seeds": ",".join(str(s) for s in row.seeds),
                "param_count": row.param_count,
                "flops_per_image": row.flops_per_image,
                "mean_acc_pp": f"{row.mean_acc_pp:.4f}",
                "std_acc_pp": _fmt_opt(row.std_acc_pp, 4),
                "ci_low_pp": _fmt_opt(row.ci_low_pp, 4),
                "ci_high_pp": _fmt_opt(row.ci_high_pp, 4),
                "delta_vs_distinct_mean_pp": _fmt_opt(
                    delta.mean_diff_pp if delta is not None else None, 4
                ),
                "delta_vs_distinct_ci_low_pp": _fmt_opt(
                    delta.ci_low_pp if delta is not None else None, 4
                ),
                "delta_vs_distinct_ci_high_pp": _fmt_opt(
                    delta.ci_high_pp if delta is not None else None, 4
                ),
                "mean_loss": f"{row.mean_loss:.6f}",
                "mean_wall_seconds": f"{row.mean_wall_seconds:.3f}",
            }
        )
    _write_csv_atomic(path, fieldnames, rows)


def _write_hypotheses_csv(
    path: Path,
    hypotheses: dict[str, HypothesisVerdict],
) -> None:
    fieldnames = ("hypothesis", "statement", "verdict", "summary")
    rows = [
        {
            "hypothesis": verdict.hypothesis,
            "statement": verdict.statement,
            "verdict": verdict.verdict,
            "summary": verdict.summary,
        }
        for _, verdict in sorted(hypotheses.items())
    ]
    _write_csv_atomic(path, fieldnames, rows)


def _write_mcnemar_csv(
    path: Path,
    mcnemar_results: Sequence[PairedMcNemarComparison],
) -> None:
    fieldnames = (
        "dataset",
        "sample_size",
        "seed",
        "target_split",
        "use_ema",
        "arm_a",
        "arm_b",
        "total_images",
        "both_correct",
        "a_only_correct",
        "b_only_correct",
        "both_wrong",
        "discordant_pairs",
        "acc_a_pp",
        "acc_b_pp",
        "diff_pp",
        "exact_p_value",
    )
    rows = [
        {
            "dataset": item.dataset,
            "sample_size": item.sample_size,
            "seed": item.seed,
            "target_split": item.target_split,
            "use_ema": item.use_ema,
            "arm_a": item.arm_a,
            "arm_b": item.arm_b,
            "total_images": item.result.total_images,
            "both_correct": item.result.both_correct,
            "a_only_correct": item.result.a_only_correct,
            "b_only_correct": item.result.b_only_correct,
            "both_wrong": item.result.both_wrong,
            "discordant_pairs": item.result.discordant_pairs,
            "acc_a_pp": f"{100.0 * item.result.acc_a:.4f}",
            "acc_b_pp": f"{100.0 * item.result.acc_b:.4f}",
            "diff_pp": f"{item.result.diff_pp:.4f}",
            "exact_p_value": f"{item.result.exact_p_value:.12g}",
        }
        for item in mcnemar_results
    ]
    _write_csv_atomic(path, fieldnames, rows)


def _write_markdown_report(
    path: Path,
    *,
    dataset: str,
    mode: RunMode,
    metric: AccuracyMetric,
    confidence_level: float,
    merged: MergedShardDataset,
    arm_summaries: Sequence[ArmSampleSummary],
    hypotheses: dict[str, HypothesisVerdict],
    mcnemar_results: Sequence[PairedMcNemarComparison],
) -> None:
    pct = int(round(confidence_level * 100))
    lines: list[str] = [
        f"# Analysis report for {dataset} ({mode})",
        "",
        f"Evaluation metric: `{metric}` with {pct}% two-sided paired Student-t intervals.",
        "",
        "## Shard merge status",
        "",
        f"- Merged Runs: {len(merged.runs)} of {len(merged.expected_run_ids)} expected",
        f"- Missing Runs: {len(merged.missing_run_ids)}",
        f"- Unexpected Runs: {len(merged.unexpected_run_ids)}",
        f"- Identical duplicate IDs deduplicated: {len(merged.duplicate_identical_ids)}",
        f"- Conflicting duplicate IDs: {len(merged.conflicts)}",
        f"- Loaded Probes: {len(merged.probes)}",
        "",
        "## Hypothesis verdicts",
        "",
        "| Hypothesis | Statement | Verdict | Summary |",
        "| --- | --- | --- | --- |",
    ]
    for _, verdict in sorted(hypotheses.items()):
        lines.append(
            f"| {verdict.hypothesis} | {verdict.statement} "
            f"| {verdict.verdict} | {verdict.summary} |"
        )

    lines.extend(["", "## Sample Size summary", ""])
    if arm_summaries:
        lines.append(
            "| Arm | Sample Size | Seeds | Mean acc (%) | Std (pp) | Delta vs Distinct (pp) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
        for row in arm_summaries:
            std_text = f"{row.std_acc_pp:.2f}" if row.std_acc_pp is not None else "n/a"
            if row.delta_vs_distinct is not None:
                d = row.delta_vs_distinct
                delta_text = f"{d.mean_diff_pp:+.2f} [{d.ci_low_pp:+.2f}, {d.ci_high_pp:+.2f}]"
            else:
                delta_text = "n/a"
            lines.append(
                f"| {row.arm} | {row.sample_size} | {row.n_seeds} | "
                f"{row.mean_acc_pp:.2f} | {std_text} | {delta_text} |"
            )
    else:
        lines.append("No Runs matched the requested dataset and mode.")

    if mcnemar_results:
        lines.extend(
            [
                "",
                "## Probe paired McNemar tests",
                "",
                "| Sample Size | Seed | Pair | A only | B only | Diff (pp) | Exact p |",
                "| ---: | ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in mcnemar_results:
            r = item.result
            lines.append(
                f"| {item.sample_size} | {item.seed} | {item.arm_a} vs {item.arm_b} | "
                f"{r.a_only_correct} | {r.b_only_correct} | {r.diff_pp:+.2f} | "
                f"{r.exact_p_value:.6g} |"
            )

    if merged.probes:
        lines.extend(["", "## Probe calibration summary", ""])
        lines.append("| Probe | Arm | Sample Size | Temp | ECE before | ECE after |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for probe in merged.probes:
            cal = probe.calibration
            lines.append(
                f"| {probe.probe_id} | {probe.arm} | {probe.sample_size} | "
                f"{cal.fitted_temperature:.3f} | {cal.target_ece_before:.4f} | "
                f"{cal.target_ece_after:.4f} |"
            )

    lines.append("")
    _write_bytes_atomic(path, "\n".join(lines).encode("utf-8"))


def _render_sample_size_curves(
    arm_summaries: Sequence[ArmSampleSummary],
    *,
    dataset: str,
    metric: AccuracyMetric,
    confidence_level: float,
    h1_threshold_pp: float,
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

    for idx, arm in enumerate(sorted(by_arm)):
        entries = sorted(by_arm[arm], key=lambda r: r.sample_size)
        xs = np.array([r.sample_size for r in entries], dtype=np.float64)
        ys = np.array([r.mean_acc_pp for r in entries], dtype=np.float64)
        color = _arm_color(arm, idx)
        marker = _arm_marker(arm)

        ci_pairs = [
            (r.mean_acc_pp - r.ci_low_pp, r.ci_high_pp - r.mean_acc_pp)
            for r in entries
            if r.ci_low_pp is not None and r.ci_high_pp is not None
        ]
        if len(ci_pairs) == len(entries):
            err_low = np.array([pair[0] for pair in ci_pairs], dtype=np.float64)
            err_high = np.array([pair[1] for pair in ci_pairs], dtype=np.float64)
            ax_acc.errorbar(
                xs,
                ys,
                yerr=[err_low, err_high],
                label=arm,
                color=color,
                marker=marker,
                capsize=3.0,
                linewidth=1.8,
            )
        else:
            ax_acc.plot(xs, ys, label=arm, color=color, marker=marker, linewidth=1.8)

        delta_entries = [r for r in entries if r.delta_vs_distinct is not None]
        if delta_entries:
            d_xs = np.array([r.sample_size for r in delta_entries], dtype=np.float64)
            d_ys = np.array(
                [r.delta_vs_distinct.mean_diff_pp for r in delta_entries if r.delta_vs_distinct],
                dtype=np.float64,
            )
            d_low = np.array(
                [
                    r.delta_vs_distinct.mean_diff_pp - r.delta_vs_distinct.ci_low_pp
                    for r in delta_entries
                    if r.delta_vs_distinct
                ],
                dtype=np.float64,
            )
            d_high = np.array(
                [
                    r.delta_vs_distinct.ci_high_pp - r.delta_vs_distinct.mean_diff_pp
                    for r in delta_entries
                    if r.delta_vs_distinct
                ],
                dtype=np.float64,
            )
            ax_delta.errorbar(
                d_xs,
                d_ys,
                yerr=[d_low, d_high],
                label=f"{arm} - Distinct",
                color=color,
                marker=marker,
                capsize=3.0,
                linewidth=1.8,
            )

    ax_delta.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0, label="0.0 pp parity")
    ax_delta.axhline(
        h1_threshold_pp,
        color="#777777",
        linestyle=":",
        linewidth=1.0,
        label=f"+{h1_threshold_pp:.1f} pp threshold",
    )

    for ax in (ax_acc, ax_delta):
        if use_log_x:
            ax.set_xscale("log")
        ax.set_xticks(all_sizes)
        ax.set_xticklabels([str(s) for s in all_sizes])
        ax.set_xlabel("Sample Size (training images)")
        ax.grid(True, linestyle="--", alpha=0.3)

    ax_acc.set_ylabel(f"Accuracy (%) [{metric}]")
    ax_acc.set_title(f"{dataset}: accuracy by Sample Size ({pct}% CI)")
    ax_acc.legend(fontsize=8, frameon=True)

    ax_delta.set_ylabel("Paired difference vs Distinct (pp)")
    ax_delta.set_title(f"Paired gain vs Distinct ({pct}% CI)")
    if ax_delta.has_data():
        ax_delta.legend(fontsize=8, frameon=True)

    fig.tight_layout()
    return _render_figure_bytes(fig)


def _render_probe_early_exit_and_cosine(probes: Sequence[ProbeResult]) -> bytes:
    fig = Figure(figsize=(11.0, 4.6))
    ax_exit = fig.add_subplot(1, 2, 1)
    ax_cos = fig.add_subplot(1, 2, 2)

    straightness_by_arm: dict[str, list[float]] = defaultdict(list)
    for idx, probe in enumerate(probes):
        color = _arm_color(probe.arm, idx)
        marker = _arm_marker(probe.arm)
        label = f"{probe.arm} (N={probe.sample_size}, s={probe.seed})"
        ee = probe.trajectory.early_exit
        if ee:
            passes = [entry.pass_number for entry in ee]
            accs = [100.0 * entry.accuracy for entry in ee]
            ax_exit.plot(passes, accs, color=color, marker=marker, label=label, linewidth=1.6)
        cosines = probe.trajectory.consecutive_cosines
        if cosines:
            transitions = list(range(1, len(cosines) + 1))
            ax_cos.plot(
                transitions,
                list(cosines),
                color=color,
                marker=marker,
                label=f"{label}, str={probe.trajectory.straightness:.2f}",
                linewidth=1.6,
            )
            straightness_by_arm[probe.arm].append(probe.trajectory.straightness)

    ax_exit.set_xlabel("Pass number")
    ax_exit.set_ylabel("Frozen-head accuracy (%)")
    ax_exit.set_title("Probe early-exit accuracy across Passes")
    ax_exit.grid(True, linestyle="--", alpha=0.3)
    if ax_exit.has_data():
        ax_exit.legend(fontsize=7, frameon=True)

    ax_cos.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
    ax_cos.set_ylim(-1.05, 1.05)
    ax_cos.set_xlabel("Pass transition index")
    ax_cos.set_ylabel("cos(Delta x_t, Delta x_{t+1})")
    ax_cos.set_title("Consecutive Pass increment cosine")
    ax_cos.grid(True, linestyle="--", alpha=0.3)
    if ax_cos.has_data():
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
    confs = np.array([row.calibrated_confidence for row in predictions], dtype=np.float64)
    confs = np.clip(confs, 0.0, 1.0)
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
        if bin_idx == 0:
            mask = (confs >= low) & (confs <= high)
        else:
            mask = (confs > low) & (confs <= high)
        if not np.any(mask):
            continue
        xs.append(float(confs[mask].mean()))
        ys.append(float(correct[mask].mean()))
    return xs, ys


def _render_probe_calibration_curves(probes: Sequence[ProbeResult]) -> bytes:
    fig = Figure(figsize=(11.0, 4.6))
    ax_rel = fig.add_subplot(1, 2, 1)
    ax_ece = fig.add_subplot(1, 2, 2)

    ax_rel.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#333333", label="Perfect")
    by_arm_cal: dict[str, list[ProbeResult]] = defaultdict(list)
    for idx, probe in enumerate(probes):
        by_arm_cal[probe.arm].append(probe)
        if probe.predictions:
            xs, ys = _reliability_points(probe.predictions, probe.calibration.num_bins)
            if xs:
                ax_rel.plot(
                    xs,
                    ys,
                    color=_arm_color(probe.arm, idx),
                    marker=_arm_marker(probe.arm),
                    linewidth=1.5,
                    label=(
                        f"{probe.arm} (N={probe.sample_size}, "
                        f"T={probe.calibration.fitted_temperature:.2f})"
                    ),
                )

    ax_rel.set_xlim(0.0, 1.0)
    ax_rel.set_ylim(0.0, 1.0)
    ax_rel.set_xlabel("Mean calibrated confidence")
    ax_rel.set_ylabel("Empirical accuracy")
    ax_rel.set_title("Reliability curves after temperature scaling")
    ax_rel.grid(True, linestyle="--", alpha=0.3)
    ax_rel.legend(fontsize=7, frameon=True)

    arms = sorted(by_arm_cal)
    positions = np.arange(len(arms), dtype=np.float64)
    width = 0.36
    before_vals = [
        math.fsum(p.calibration.target_ece_before for p in by_arm_cal[arm]) / len(by_arm_cal[arm])
        for arm in arms
    ]
    after_vals = [
        math.fsum(p.calibration.target_ece_after for p in by_arm_cal[arm]) / len(by_arm_cal[arm])
        for arm in arms
    ]
    ax_ece.bar(positions - width / 2.0, before_vals, width=width, color="#E69F00", label="Before")
    ax_ece.bar(positions + width / 2.0, after_vals, width=width, color="#0072B2", label="After")
    for idx, arm in enumerate(arms):
        mean_t = (
            math.fsum(p.calibration.fitted_temperature for p in by_arm_cal[arm])
            / len(by_arm_cal[arm])
        )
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
    ax_ece.set_xticklabels(arms, rotation=15, ha="right")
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


def _per_class_disagreement(
    probe_a: ProbeResult,
    probe_b: ProbeResult,
) -> tuple[list[int], list[int], list[int]]:
    map_a = {row.index: row for row in probe_a.predictions}
    map_b = {row.index: row for row in probe_b.predictions}
    a_only: dict[int, int] = defaultdict(int)
    b_only: dict[int, int] = defaultdict(int)
    classes: set[int] = set()
    for idx in sorted(set(map_a) & set(map_b)):
        row_a = map_a[idx]
        row_b = map_b[idx]
        classes.add(row_a.true_label)
        ca = row_a.predicted_label == row_a.true_label
        cb = row_b.predicted_label == row_b.true_label
        if ca and not cb:
            a_only[row_a.true_label] += 1
        elif cb and not ca:
            b_only[row_a.true_label] += 1
    ordered = sorted(classes)
    return ordered, [a_only[c] for c in ordered], [b_only[c] for c in ordered]


def _render_probe_paired_error_grid(
    mcnemar_results: Sequence[PairedMcNemarComparison],
    probes: Sequence[ProbeResult],
) -> bytes:
    selected = _select_grid_comparisons(mcnemar_results)
    probe_index = {
        (p.dataset, p.sample_size, p.seed, p.target_split, p.use_ema, p.arm): p for p in probes
    }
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
        ax_mat.imshow(matrix, cmap="Blues", aspect="auto")
        labels = [
            [f"Both ok\n{res.both_correct}", f"{item.arm_a} only\n{res.a_only_correct}"],
            [f"{item.arm_b} only\n{res.b_only_correct}", f"Both err\n{res.both_wrong}"],
        ]
        vmax = float(np.max(matrix))
        if vmax <= 0.0:
            vmax = 1.0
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

        key_a = (
            item.dataset,
            item.sample_size,
            item.seed,
            item.target_split,
            item.use_ema,
            item.arm_a,
        )
        key_b = (
            item.dataset,
            item.sample_size,
            item.seed,
            item.target_split,
            item.use_ema,
            item.arm_b,
        )
        if key_a in probe_index and key_b in probe_index:
            classes, a_only, b_only = _per_class_disagreement(
                probe_index[key_a], probe_index[key_b]
            )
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


def write_analysis_tables_and_figures(
    *,
    output_dir: Path,
    dataset: str,
    mode: RunMode,
    metric: AccuracyMetric,
    confidence_level: float,
    merged: MergedShardDataset,
    arm_summaries: Sequence[ArmSampleSummary],
    hypotheses: dict[str, HypothesisVerdict],
    mcnemar_results: Sequence[PairedMcNemarComparison],
    h1_threshold_pp: float,
    render_figures: bool = True,
) -> dict[str, str]:
    """Write CSV tables, Markdown report, and verified PNG figures into output_dir."""
    generated: dict[str, str] = {}

    if arm_summaries:
        summary_csv = output_dir / "sample_size_summary.csv"
        _write_summary_csv(summary_csv, arm_summaries)
        generated["sample_size_summary.csv"] = str(summary_csv)

    verdicts_csv = output_dir / "hypothesis_verdicts.csv"
    _write_hypotheses_csv(verdicts_csv, hypotheses)
    generated["hypothesis_verdicts.csv"] = str(verdicts_csv)

    if mcnemar_results:
        mcnemar_csv = output_dir / "mcnemar_summary.csv"
        _write_mcnemar_csv(mcnemar_csv, mcnemar_results)
        generated["mcnemar_summary.csv"] = str(mcnemar_csv)

    report_md = output_dir / "analysis_report.md"
    _write_markdown_report(
        report_md,
        dataset=dataset,
        mode=mode,
        metric=metric,
        confidence_level=confidence_level,
        merged=merged,
        arm_summaries=arm_summaries,
        hypotheses=hypotheses,
        mcnemar_results=mcnemar_results,
    )
    generated["analysis_report.md"] = str(report_md)

    if not render_figures:
        return generated

    if arm_summaries:
        curves_path = output_dir / "sample_size_curves.png"
        _write_bytes_atomic(
            curves_path,
            _render_sample_size_curves(
                arm_summaries,
                dataset=dataset,
                metric=metric,
                confidence_level=confidence_level,
                h1_threshold_pp=h1_threshold_pp,
            ),
        )
        generated["sample_size_curves.png"] = str(curves_path)

    if any(probe.trajectory.early_exit for probe in merged.probes):
        traj_path = output_dir / "probe_early_exit_and_cosine.png"
        _write_bytes_atomic(traj_path, _render_probe_early_exit_and_cosine(merged.probes))
        generated["probe_early_exit_and_cosine.png"] = str(traj_path)

    if merged.probes:
        cal_path = output_dir / "probe_calibration_curves.png"
        _write_bytes_atomic(cal_path, _render_probe_calibration_curves(merged.probes))
        generated["probe_calibration_curves.png"] = str(cal_path)

    if mcnemar_results:
        grid_path = output_dir / "probe_paired_error_grid.png"
        _write_bytes_atomic(
            grid_path,
            _render_probe_paired_error_grid(mcnemar_results, merged.probes),
        )
        generated["probe_paired_error_grid.png"] = str(grid_path)

    return generated
