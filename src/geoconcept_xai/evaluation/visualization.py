"""Dependency-free SVG plots for evaluation reports."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Sequence


def _svg_start(title: str, width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(title)}">',
        "<style>text{font-family:Arial,sans-serif;fill:#26364a}"
        ".axis{stroke:#8091a4;stroke-width:1}.grid{stroke:#d9e1e8;stroke-width:1}"
        ".line{fill:none;stroke:#1d78a5;stroke-width:3}"
        ".point{fill:#1d78a5}.correct{fill:#318b73}.incorrect{fill:#d37555}</style>",
        f'<text x="{width / 2:g}" y="26" text-anchor="middle" font-size="16">'
        f"{escape(title)}</text>",
    ]


def _write_svg(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([*lines, "</svg>"]) + "\n", encoding="utf-8")


def write_reliability_diagram(
    path: Path,
    calibration: dict[str, Any],
    title: str,
) -> None:
    width, height = 540, 410
    left, top, chart = 66, 52, 330
    lines = _svg_start(title, width, height)
    for tick in range(6):
        value = tick / 5
        x = left + value * chart
        y = top + (1 - value) * chart
        lines.extend([
            f'<line class="grid" x1="{left}" y1="{y:g}" x2="{left + chart}" y2="{y:g}"/>',
            f'<line class="grid" x1="{x:g}" y1="{top}" x2="{x:g}" y2="{top + chart}"/>',
            f'<text x="{x:g}" y="{top + chart + 20}" text-anchor="middle" font-size="11">{value:.1f}</text>',
            f'<text x="{left - 12}" y="{y + 4:g}" text-anchor="end" font-size="11">{value:.1f}</text>',
        ])
    lines.extend([
        f'<line class="axis" x1="{left}" y1="{top + chart}" x2="{left + chart}" y2="{top + chart}"/>',
        f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + chart}"/>',
        f'<line x1="{left}" y1="{top + chart}" x2="{left + chart}" y2="{top}" stroke="#a8b4c0" stroke-dasharray="5 4"/>',
        f'<text x="{left + chart / 2}" y="{height - 18}" text-anchor="middle" font-size="12">Mean maximum softmax probability</text>',
        f'<text transform="translate(18 {top + chart / 2}) rotate(-90)" text-anchor="middle" font-size="12">Accuracy</text>',
    ])
    points = []
    for item in calibration.get("calibration_bins", []):
        x = left + item["mean_confidence"] * chart
        y = top + (1 - item["accuracy"]) * chart
        points.append(f"{x:g},{y:g}")
        lines.append(
            f'<circle class="point" cx="{x:g}" cy="{y:g}" r="4">'
            f'<title>bin {item["bin_index"]}, n={item["sample_count"]}, '
            f'probability={item["mean_confidence"]:.3f}, accuracy={item["accuracy"]:.3f}</title></circle>'
        )
    if points:
        lines.append(f'<polyline class="line" points="{" ".join(points)}"/>')
    _write_svg(path, lines)


def write_confidence_calibration_plot(
    path: Path,
    confidence: Sequence[float],
    correct: Sequence[bool],
    title: str,
    num_bins: int = 15,
) -> None:
    width, height = 540, 340
    left, top, chart_width, chart_height = 58, 50, 450, 225
    edges = [index / num_bins for index in range(num_bins + 1)]
    correct_counts = [0] * num_bins
    incorrect_counts = [0] * num_bins
    for score, is_correct in zip(confidence, correct):
        index = min(int(float(score) * num_bins), num_bins - 1)
        target = correct_counts if is_correct else incorrect_counts
        target[index] += 1
    maximum = max([*correct_counts, *incorrect_counts, 1])
    slot = chart_width / num_bins
    lines = _svg_start(title, width, height)
    lines.append(f'<line class="axis" x1="{left}" y1="{top + chart_height}" x2="{left + chart_width}" y2="{top + chart_height}"/>')
    for index, (good, bad) in enumerate(zip(correct_counts, incorrect_counts)):
        x = left + index * slot + 2
        good_height = good / maximum * chart_height
        bad_height = bad / maximum * chart_height
        lines.append(f'<rect class="correct" x="{x:g}" y="{top + chart_height - good_height:g}" width="{slot * 0.42:g}" height="{good_height:g}"><title>correct {good}</title></rect>')
        lines.append(f'<rect class="incorrect" x="{x + slot * 0.44:g}" y="{top + chart_height - bad_height:g}" width="{slot * 0.42:g}" height="{bad_height:g}"><title>incorrect {bad}</title></rect>')
        if index % 2 == 0:
            lines.append(f'<text x="{left + (index + 0.5) * slot:g}" y="{top + chart_height + 18}" text-anchor="middle" font-size="9">{edges[index]:.1f}</text>')
    lines.extend([
        f'<text x="{left + chart_width / 2}" y="{height - 14}" text-anchor="middle" font-size="12">Maximum softmax probability (uncalibrated score)</text>',
        f'<text transform="translate(17 {top + chart_height / 2}) rotate(-90)" text-anchor="middle" font-size="12">Sample count</text>',
        '<rect class="correct" x="335" y="35" width="10" height="10"/><text x="350" y="44" font-size="10">correct</text>',
        '<rect class="incorrect" x="410" y="35" width="10" height="10"/><text x="425" y="44" font-size="10">incorrect</text>',
    ])
    _write_svg(path, lines)


def write_per_class_reliability(
    path: Path,
    class_calibrations: Sequence[dict[str, Any]],
    title: str,
) -> None:
    width, height = 600, 430
    left, top, chart = 68, 52, 330
    colors = ["#1d78a5", "#c06c45", "#318b73", "#805ca8", "#b58a25"]
    lines = _svg_start(title, width, height)
    for tick in range(6):
        value = tick / 5
        x = left + value * chart
        y = top + (1 - value) * chart
        lines.extend([
            f'<line class="grid" x1="{left}" y1="{y:g}" x2="{left + chart}" y2="{y:g}"/>',
            f'<line class="grid" x1="{x:g}" y1="{top}" x2="{x:g}" y2="{top + chart}"/>',
        ])
    lines.append(f'<line x1="{left}" y1="{top + chart}" x2="{left + chart}" y2="{top}" stroke="#a8b4c0" stroke-dasharray="5 4"/>')
    for class_index, item in enumerate(class_calibrations):
        calibration = item.get("calibration")
        if calibration is None:
            continue
        color = colors[class_index % len(colors)]
        points = []
        for bin_item in calibration.get("calibration_bins", []):
            x = left + bin_item["mean_confidence"] * chart
            y = top + (1 - bin_item["accuracy"]) * chart
            points.append(f"{x:g},{y:g}")
        if points:
            lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(points)}"/>')
        legend_y = 52 + class_index * 19
        lines.append(f'<line x1="430" y1="{legend_y}" x2="450" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<text x="456" y="{legend_y + 4}" font-size="10">{escape(item["class_name"])}</text>')
    lines.extend([
        f'<line class="axis" x1="{left}" y1="{top + chart}" x2="{left + chart}" y2="{top + chart}"/>',
        f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + chart}"/>',
        f'<text x="{left + chart / 2}" y="{height - 18}" text-anchor="middle" font-size="12">One-vs-rest class probability</text>',
        f'<text transform="translate(18 {top + chart / 2}) rotate(-90)" text-anchor="middle" font-size="12">One-vs-rest accuracy</text>',
    ])
    _write_svg(path, lines)
