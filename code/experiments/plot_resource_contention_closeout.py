#!/usr/bin/env python3
"""Plot resource, telemetry-overhead, and read-contention closeout rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "artifacts" / "validation" / "resource_contention_closeout" / "resource_contention_closeout.json"
DEFAULT_OVERHEAD_PDF = ROOT / "Paper" / "Figures" / "fig_resource_overhead.pdf"
DEFAULT_OVERHEAD_PNG = ROOT / "Paper" / "Figures" / "fig_resource_overhead.png"
DEFAULT_FOOTPRINT_PDF = ROOT / "Paper" / "Figures" / "fig_resource_footprint_breakdown.pdf"
DEFAULT_FOOTPRINT_PNG = ROOT / "Paper" / "Figures" / "fig_resource_footprint_breakdown.png"
DEFAULT_READ_PDF = ROOT / "Paper" / "Figures" / "fig_resource_read_contention.pdf"
DEFAULT_READ_PNG = ROOT / "Paper" / "Figures" / "fig_resource_read_contention.png"

BLUE = "#4c78a8"
GREEN = "#197278"
RED = "#c44e52"
GRAY = "#6f7782"
ORANGE = "#d89000"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def cases_by_name(payload: dict) -> dict[str, dict]:
    return {case["case"]: case for case in payload["mixed_cases"]}


def plot_overhead(ax: plt.Axes, payload: dict) -> None:
    cases = cases_by_name(payload)
    names = ["baseline_70_30", "telemetry_poll_20ms", "throttle_low_pressure"]
    labels = ["base", "poll", "check"]
    throughput = [cases[name]["summary"]["throughput_mib_s_median"] for name in names]
    p99 = [cases[name]["summary"]["latency_p99_us_median"] for name in names]
    x = np.arange(len(names))
    bars = ax.bar(x, throughput, color=[GRAY, BLUE, GREEN], width=0.58)
    ax.set_ylabel("MiB/s")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, max(throughput) * 1.28)
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, throughput):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.25,
                f"{value:.1f}", ha="center", va="bottom", fontsize=5.8)
    ax2 = ax.twinx()
    ax2.plot(x, p99, color=RED, marker="D", linewidth=1.2, markersize=3.4)
    ax2.set_ylabel("p99 us")
    ax2.set_ylim(0, max(p99) * 1.35)
    for xpos, value in zip(x, p99):
        ax2.text(xpos, value + 0.7, f"{value:.1f}", ha="center",
                 va="bottom", fontsize=5.6, color=RED)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax.set_title("70/30 overhead")


def plot_footprint(ax: plt.Axes, payload: dict) -> None:
    baseline = cases_by_name(payload)["baseline_70_30"]
    summary = baseline["summary"]
    footprint = baseline["storage_footprint"]["bytes_by_class"]
    rss = float(summary["daemon_rss_mib_peak_median"])
    data = float(footprint["data_sidecar"]) / (1024 * 1024)
    journal = float(footprint["journal_sidecar"]) / (1024 * 1024)
    xattr = float(footprint["xattr_bytes"]) / 1024
    labels = ["RSS", "data\nsidecar", "journal\nsidecar", "xattr\nKiB"]
    vals = [rss, data, journal, xattr]
    bars = ax.bar(np.arange(len(vals)), vals, color=[GREEN, BLUE, ORANGE, GRAY], width=0.62)
    ax.set_ylabel("MiB / KiB")
    ax.set_xticks(np.arange(len(vals)), labels)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(0, max(vals) * 1.25)
    for bar, value in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, value + max(vals) * 0.025,
                f"{value:.1f}", ha="center", va="bottom", fontsize=5.7)
    ax.text(0.98, 0.92, "managed=0", transform=ax.transAxes, ha="right",
            va="top", fontsize=5.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Footprint")


def plot_read_contention(ax: plt.Axes, payload: dict) -> None:
    read = payload["read_recovery_contention"]
    rows = [
        ("read", read["read_only_summary"], GRAY),
        ("read+writer", read["read_with_writer_summary"], GREEN),
    ]
    x = np.arange(len(rows))
    read_mib = [row["read_mib_s_median"] for _, row, _ in rows]
    p99 = [row["read_p99_us_median"] for _, row, _ in rows]
    bars = ax.bar(x, read_mib, color=[color for _, _, color in rows], width=0.58)
    ax.set_ylabel("Read MiB/s")
    ax.set_xticks(x, [label for label, _, _ in rows])
    ax.set_ylim(0, max(read_mib) * 1.28)
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, read_mib):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 3.0,
                f"{value:.0f}", ha="center", va="bottom", fontsize=5.8)
    ax2 = ax.twinx()
    ax2.plot(x, p99, color=RED, marker="D", linewidth=1.2, markersize=3.4)
    ax2.set_ylabel("p99 us")
    ax2.set_ylim(0, max(p99) * 1.35)
    for xpos, value in zip(x, p99):
        ax2.text(xpos, value + 0.8, f"{value:.1f}", ha="center",
                 va="bottom", fontsize=5.6, color=RED)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax.set_title("Post-remount reads")


def save_panel(plotter, payload: dict, pdf: Path, png: Path, size: tuple[float, float]) -> None:
    fig, ax = plt.subplots(figsize=size)
    plotter(ax, payload)
    ax.tick_params(axis="both", labelsize=6.0, length=2)
    fig.tight_layout(pad=0.30)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--overhead-pdf", type=Path, default=DEFAULT_OVERHEAD_PDF)
    parser.add_argument("--overhead-png", type=Path, default=DEFAULT_OVERHEAD_PNG)
    parser.add_argument("--footprint-pdf", type=Path, default=DEFAULT_FOOTPRINT_PDF)
    parser.add_argument("--footprint-png", type=Path, default=DEFAULT_FOOTPRINT_PNG)
    parser.add_argument("--read-pdf", type=Path, default=DEFAULT_READ_PDF)
    parser.add_argument("--read-png", type=Path, default=DEFAULT_READ_PNG)
    args = parser.parse_args()

    payload = load_json(args.input)
    plt.rcParams.update({"font.size": 6.8, "pdf.fonttype": 42, "ps.fonttype": 42})
    save_panel(plot_overhead, payload, args.overhead_pdf, args.overhead_png, (2.15, 1.35))
    save_panel(plot_footprint, payload, args.footprint_pdf, args.footprint_png, (2.20, 1.35))
    save_panel(plot_read_contention, payload, args.read_pdf, args.read_png, (2.30, 1.35))
    print(json.dumps({
        "overhead_pdf": str(args.overhead_pdf.relative_to(ROOT)),
        "footprint_pdf": str(args.footprint_pdf.relative_to(ROOT)),
        "read_pdf": str(args.read_pdf.relative_to(ROOT)),
        "source": str(args.input.relative_to(ROOT)),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
