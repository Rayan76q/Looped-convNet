"""Pure CSV table and Markdown report formatters for Sweep analysis results."""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from looped_convnext.analysis import (
        AnalysisReport,
        ArmSampleSummary,
        HypothesisVerdict,
        PairedMcNemarComparison,
    )


def _fmt_opt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def _encode_csv(fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8")


def _format_summary_csv(arm_summaries: Sequence[ArmSampleSummary]) -> bytes:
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
    return _encode_csv(fieldnames, rows)


def _format_hypotheses_csv(hypotheses: dict[str, HypothesisVerdict]) -> bytes:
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
    return _encode_csv(fieldnames, rows)


def _format_mcnemar_csv(mcnemar_results: Sequence[PairedMcNemarComparison]) -> bytes:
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
    return _encode_csv(fieldnames, rows)


def _format_markdown_report(report: AnalysisReport) -> bytes:
    pct = int(round(report.confidence_level * 100))
    weights_label = "EMA" if report.probe_use_ema else "online"
    merged = report.merged
    lines: list[str] = [
        f"# Analysis report for {report.dataset}",
        "",
        f"Evaluation metric: `{report.metric}` with {pct}% two-sided paired Student-t intervals.",
        f"Probe filter: `{report.probe_target_split}` split, {weights_label} weights.",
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
    for _, verdict in sorted(report.hypotheses.items()):
        lines.append(
            f"| {verdict.hypothesis} | {verdict.statement} "
            f"| {verdict.verdict} | {verdict.summary} |"
        )

    lines.extend(["", "## Sample Size summary", ""])
    if report.arm_summaries:
        lines.append(
            "| Arm | Sample Size | Seeds | Mean acc (%) | Std (pp) | Delta vs Distinct (pp) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
        for row in report.arm_summaries:
            std_text = f"{row.std_acc_pp:.2f}" if row.std_acc_pp is not None else "n/a"
            if row.delta_vs_distinct is not None:
                delta = row.delta_vs_distinct
                delta_text = (
                    f"{delta.mean_diff_pp:+.2f} "
                    f"[{delta.ci_low_pp:+.2f}, {delta.ci_high_pp:+.2f}]"
                )
            else:
                delta_text = "n/a"
            lines.append(
                f"| {row.arm} | {row.sample_size} | {row.n_seeds} | "
                f"{row.mean_acc_pp:.2f} | {std_text} | {delta_text} |"
            )
    else:
        lines.append("No Runs matched the requested dataset.")

    if report.mcnemar_results:
        lines.extend(
            [
                "",
                "## Probe paired McNemar tests",
                "",
                "| Sample Size | Seed | Split | Weights | Pair | A only | B only | Diff (pp) "
                "| Exact p |",
                "| ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in report.mcnemar_results:
            res = item.result
            w_tag = "EMA" if item.use_ema else "online"
            lines.append(
                f"| {item.sample_size} | {item.seed} | {item.target_split} | {w_tag} "
                f"| {item.arm_a} vs {item.arm_b} | {res.a_only_correct} | {res.b_only_correct} "
                f"| {res.diff_pp:+.2f} | {res.exact_p_value:.6g} |"
            )

    if merged.probes:
        lines.extend(["", "## Probe calibration summary", ""])
        lines.append(
            "| Probe | Arm | Sample Size | Split | Weights | Temp | ECE before | ECE after |"
        )
        lines.append("| --- | --- | ---: | --- | --- | ---: | ---: | ---: |")
        for probe in merged.probes:
            cal = probe.calibration
            w_tag = "EMA" if probe.use_ema else "online"
            lines.append(
                f"| {probe.probe_id} | {probe.arm} | {probe.sample_size} "
                f"| {probe.target_split} | {w_tag} | {cal.fitted_temperature:.3f} "
                f"| {cal.target_ece_before:.4f} | {cal.target_ece_after:.4f} |"
            )

    lines.append("")
    return "\n".join(lines).encode("utf-8")


def format_analysis_tables(report: AnalysisReport) -> dict[str, bytes]:
    """Format defense-ready CSV tables and Markdown report as UTF-8 byte payloads."""
    artifacts: dict[str, bytes] = {
        "hypothesis_verdicts.csv": _format_hypotheses_csv(report.hypotheses),
        "analysis_report.md": _format_markdown_report(report),
    }
    if report.arm_summaries:
        artifacts["sample_size_summary.csv"] = _format_summary_csv(report.arm_summaries)
    if report.mcnemar_results:
        artifacts["mcnemar_summary.csv"] = _format_mcnemar_csv(report.mcnemar_results)
    return artifacts
