#!/usr/bin/env python3
"""Plot targeted read-ratio, writer-scaling, and resource evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "artifacts" / "validation" / "io_resource_matrix" / "io_resource_matrix.json"
DEFAULT_READ_PDF = ROOT / "Paper" / "Figures" / "fig_io_resource_read_ratio.pdf"
DEFAULT_READ_PNG = ROOT / "Paper" / "Figures" / "fig_io_resource_read_ratio.png"
DEFAULT_WRITER_PDF = ROOT / "Paper" / "Figures" / "fig_io_resource_writer_scaling.pdf"
DEFAULT_WRITER_PNG = ROOT / "Paper" / "Figures" / "fig_io_resource_writer_scaling.png"
DEFAULT_FOOTPRINT_PDF = ROOT / "Paper" / "Figures" / "fig_io_resource_footprint.pdf"
DEFAULT_FOOTPRINT_PNG = ROOT / "Paper" / "Figures" / "fig_io_resource_footprint.png"

COLORS = {
    "plaintext": "#5f6b7a",
    "gocryptfs": "#4c78a8",
    "aegisq": "#197278",
}
LABELS = {
    "plaintext": "Plain",
    "gocryptfs": "gocryptfs",
    "aegisq": "AEGIS-Q",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def get(summary: dict, group: str, key: str, mode: str, metric: str) -> float:
    value = summary[group][key][mode][metric]
    return float(value)


def plot_read_ratio(ax, summary: dict) -> None:
    ratios = sorted(summary["read_ratio"], key=lambda item: int(item))
    x = np.array([int(item) for item in ratios])
    for mode in ("plaintext", "gocryptfs", "aegisq"):
        y = [get(summary, "read_ratio", ratio, mode, "throughput_mib_s_median") for ratio in ratios]
        ax.plot(x, y, marker="o", linewidth=1.35, markersize=3.5,
                color=COLORS[mode], label=LABELS[mode])
    ax.set_xlabel("Read share (%)")
    ax.set_ylabel("MiB/s")
    ax.set_xticks(x)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=6.0, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_writer_scaling(ax, summary: dict) -> None:
    clients = sorted(summary["writer_scaling"], key=lambda item: int(item))
    x = np.array([int(item) for item in clients])
    for mode in ("plaintext", "gocryptfs", "aegisq"):
        y = [get(summary, "writer_scaling", client, mode, "throughput_mib_s_median") for client in clients]
        ax.plot(x, y, marker="s", linewidth=1.35, markersize=3.5,
                color=COLORS[mode], label=LABELS[mode])
    ax.set_xlabel("Writer clients")
    ax.set_ylabel("MiB/s")
    ax.set_xticks(x)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_resource(ax, summary: dict) -> None:
    modes = ["gocryptfs", "aegisq"]
    x = np.arange(len(modes))
    rss = [float(summary["resource"][mode]["daemon_rss_mib_peak_median"]) for mode in modes]
    cpu = [float(summary["resource"][mode]["daemon_cpu_pct_one_core_median"]) for mode in modes]
    bars = ax.bar(x, rss, color=[COLORS[mode] for mode in modes], width=0.56)
    ax.set_xticks(x, [LABELS[mode] for mode in modes])
    ax.set_ylabel("RSS (MiB)")
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(0, max(rss) * 1.32)
    for bar, value in zip(bars, rss):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2.0, f"{value:.0f}",
                ha="center", va="bottom", fontsize=6.2)
    ax2 = ax.twinx()
    ax2.plot(x, cpu, color="#b23a48", marker="D", linewidth=1.2, markersize=3.5)
    ax2.set_ylabel("CPU (% core)")
    ax2.set_ylim(0, max(25.0, max(cpu) * 1.25))
    for xpos, value in zip(x, cpu):
        ax2.text(xpos, value + 1.2, f"{value:.1f}%", ha="center", va="bottom",
                 fontsize=6.0, color="#b23a48")
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_panel(plotter, summary: dict, pdf: Path, png: Path, size: tuple[float, float]) -> None:
    fig, ax = plt.subplots(figsize=size)
    plotter(ax, summary)
    ax.tick_params(axis="both", labelsize=6.1, length=2)
    fig.tight_layout(pad=0.35)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--read-pdf", type=Path, default=DEFAULT_READ_PDF)
    parser.add_argument("--read-png", type=Path, default=DEFAULT_READ_PNG)
    parser.add_argument("--writer-pdf", type=Path, default=DEFAULT_WRITER_PDF)
    parser.add_argument("--writer-png", type=Path, default=DEFAULT_WRITER_PNG)
    parser.add_argument("--footprint-pdf", type=Path, default=DEFAULT_FOOTPRINT_PDF)
    parser.add_argument("--footprint-png", type=Path, default=DEFAULT_FOOTPRINT_PNG)
    args = parser.parse_args()
    payload = load_json(args.input)
    summary = payload["summary"]

    plt.rcParams.update({"font.size": 6.8, "pdf.fonttype": 42, "ps.fonttype": 42})
    save_panel(plot_read_ratio, summary, args.read_pdf, args.read_png, (2.25, 1.35))
    save_panel(plot_writer_scaling, summary, args.writer_pdf, args.writer_png, (2.05, 1.35))
    save_panel(plot_resource, summary, args.footprint_pdf, args.footprint_png, (2.15, 1.35))
    print(json.dumps({
        "read_pdf": str(args.read_pdf.relative_to(ROOT)),
        "read_png": str(args.read_png.relative_to(ROOT)),
        "writer_pdf": str(args.writer_pdf.relative_to(ROOT)),
        "writer_png": str(args.writer_png.relative_to(ROOT)),
        "footprint_pdf": str(args.footprint_pdf.relative_to(ROOT)),
        "footprint_png": str(args.footprint_png.relative_to(ROOT)),
        "source": str(args.input.relative_to(ROOT)),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
