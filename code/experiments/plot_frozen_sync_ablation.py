#!/usr/bin/env python3
"""Plot frozen baseline and authenticated-publication sync ablation figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "Paper" / "Figures"
RESULTS = ROOT / "artifacts" / "results" / "paper_spine_gate"


def load_metrics(path: str) -> dict[str, float]:
    payload = json.loads((ROOT / path).read_text(encoding="utf-8"))
    metrics = payload["warm_cache_summary"]["metrics"]
    throughput = metrics["throughput_mib_s"]
    return {
        "throughput_mib_s": float(throughput["median"]),
        "ci95_low_mib_s": float(throughput["ci95_low"]),
        "ci95_high_mib_s": float(throughput["ci95_high"]),
        "p99_ms": float(metrics["latency_p99_us"]["median"]) / 1000.0,
        "overall_pass": bool(payload.get("overall_pass")),
    }


def write_rows(name: str, rows: list[dict[str, float | str]]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(
        json.dumps({"rows": rows}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    headers = list(rows[0].keys())
    lines = [",".join(headers)]
    for row in rows:
        lines.append(",".join(str(row[h]) for h in headers))
    (RESULTS / f"{name}.csv").write_text("\n".join(lines) + "\n",
                                          encoding="utf-8")


def save(fig: plt.Figure, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_first_page() -> None:
    specs = [
        ("Plaintext", "artifacts/validation/frozen_plaintext_contract/frozen_plaintext_contract.json", "#5f6b7a"),
        ("gocryptfs", "artifacts/validation/frozen_gocryptfs_contract/frozen_gocryptfs_contract.json", "#3b6fb6"),
        ("dm-crypt", "artifacts/validation/frozen_dmcrypt_contract/frozen_dmcrypt_contract.json", "#3b8b6d"),
        ("AEGIS-Q\nstrict", "artifacts/validation/frozen_aegisq_contract/frozen_aegisq_contract.json", "#197278"),
    ]
    rows = []
    for label, path, color in specs:
        metrics = load_metrics(path)
        rows.append({"label": label.replace("\n", " "), "color": color, **metrics})
    write_rows("first_page_frozen_baseline_data", rows)

    plt.rcParams.update({"font.size": 7.0, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.25, 1.72))
    y = list(range(len(rows)))
    throughput = [float(r["throughput_mib_s"]) for r in rows]
    xerr = [
        [v - float(r["ci95_low_mib_s"]) for v, r in zip(throughput, rows)],
        [float(r["ci95_high_mib_s"]) - v for v, r in zip(throughput, rows)],
    ]
    bars = ax.barh(y, throughput, color=[str(r["color"]) for r in rows],
                   height=0.62, xerr=xerr, capsize=2.0)
    ax.set_xscale("log")
    ax.set_xlabel("Throughput (MiB/s, log)")
    ax.set_yticks(y, [label for label, _, _ in specs])
    ax.tick_params(axis="both", labelsize=6.0, length=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.45)
    ax.set_xlim(min(throughput) * 0.78, max(throughput) * 2.35)
    ax.invert_yaxis()
    for bar, row in zip(bars, rows):
        value = float(row["throughput_mib_s"])
        p99 = float(row["p99_ms"])
        label_x = max(value, float(row["ci95_high_mib_s"])) * 1.08
        ax.text(label_x, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}; p99 {p99:.3f} ms",
                ha="left", va="center", fontsize=5.4)
    ax.set_title("Frozen 4 KiB fdatasync contract", fontsize=6.7)
    fig.tight_layout(pad=0.2)
    save(fig, "fig_first_page_qos")


def plot_ablation() -> None:
    specs = [
        ("lowerfs", "artifacts/validation/frozen_plaintext_contract/frozen_plaintext_contract.json", "#5f6b7a"),
        ("gocryptfs", "artifacts/validation/frozen_gocryptfs_contract/frozen_gocryptfs_contract.json", "#3b6fb6"),
        ("no durable\npublication", "artifacts/validation/frozen_aegisq_ablation_none/frozen_aegisq_contract.json", "#8a8f98"),
        ("data\nfdatasync", "artifacts/validation/frozen_aegisq_ablation_data/frozen_aegisq_contract.json", "#e0a33a"),
        ("data+journal\nfdatasync", "artifacts/validation/frozen_aegisq_ablation_data-journal/frozen_aegisq_contract.json", "#e07a36"),
        ("full publication\n(default)", "artifacts/validation/frozen_aegisq_contract/frozen_aegisq_contract.json", "#197278"),
    ]
    rows = []
    for label, path, color in specs:
        metrics = load_metrics(path)
        rows.append({"label": label.replace("\n", " "), "color": color, **metrics})
    write_rows("sync_ablation_data", rows)

    plt.rcParams.update({"font.size": 7.1, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.05, 1.95))
    x = list(range(len(rows)))
    bars = ax.bar(x, [r["throughput_mib_s"] for r in rows],
                  color=[str(r["color"]) for r in rows], width=0.64)
    ax.set_yscale("log")
    ax.set_ylabel("Throughput (MiB/s)")
    ax.set_xticks(x, [label for label, _, _ in specs])
    ax.tick_params(axis="x", labelsize=6.0, length=2)
    ax.tick_params(axis="y", labelsize=6.6, length=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.45)
    for bar, row in zip(bars, rows):
        value = float(row["throughput_mib_s"])
        ax.text(bar.get_x() + bar.get_width() / 2, value * 1.12,
                f"{value:.1f}", ha="center", va="bottom", fontsize=6.0)
    ax.set_title("Cost of additional authenticated-publication durability", fontsize=7.0)
    fig.tight_layout(pad=0.25)
    save(fig, "fig_sync_ablation")

    baseline_rows = [rows[0], rows[1], rows[-1]]
    baseline_labels = [specs[0][0], specs[1][0], specs[-1][0]]
    step_rows = rows[2:]
    step_labels = [label for label, _, _ in specs[2:]]
    for name, panel_rows, panel_labels, title, figsize in [
        ("fig_sync_ablation_baselines", baseline_rows, baseline_labels,
         "Mode-aligned baseline", (3.05, 1.95)),
        ("fig_sync_ablation_steps", step_rows, step_labels,
         "Publication-barrier steps", (3.65, 1.95)),
    ]:
        pfig, pax = plt.subplots(figsize=figsize)
        px = list(range(len(panel_rows)))
        pbars = pax.bar(px, [r["throughput_mib_s"] for r in panel_rows],
                        color=[str(r["color"]) for r in panel_rows], width=0.64)
        pax.set_yscale("log")
        pax.set_ylabel("Throughput (MiB/s)")
        pax.set_xticks(px, panel_labels)
        pax.tick_params(axis="x", labelsize=6.0, length=2)
        pax.tick_params(axis="y", labelsize=6.5, length=2)
        pax.spines["top"].set_visible(False)
        pax.spines["right"].set_visible(False)
        pax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.45)
        pmax = max(float(r["throughput_mib_s"]) for r in panel_rows)
        pmin = min(float(r["throughput_mib_s"]) for r in panel_rows)
        pax.set_ylim(pmin * 0.82, pmax * 1.45)
        for bar, row in zip(pbars, panel_rows):
            value = float(row["throughput_mib_s"])
            pax.text(bar.get_x() + bar.get_width() / 2, value * 1.12,
                     f"{value:.1f}", ha="center", va="bottom", fontsize=6.0)
        pfig.tight_layout(pad=0.25)
        save(pfig, name)


def main() -> int:
    plot_first_page()
    plot_ablation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
