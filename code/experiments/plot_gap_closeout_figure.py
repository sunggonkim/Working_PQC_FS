#!/usr/bin/env python3
"""Render Jetson edge workload-suite figures from retained evidence."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "Paper" / "Figures"
FIG.mkdir(parents=True, exist_ok=True)

PANEL_WORKLOAD = FIG / "fig_gap_workload_breadth.pdf"
PANEL_LATENCY = FIG / "fig_gap_workload_latency.pdf"
PANEL_TENSORRT = FIG / "fig_gap_tensorrt_corun.pdf"
PANEL_TAXONOMY = FIG / "fig_gap_workload_taxonomy.pdf"
PANEL_BOUNDARY = FIG / "fig_gap_claim_boundary.pdf"

FROZEN = ROOT / "artifacts" / "validation" / "frozen_aegisq_contract" / "frozen_aegisq_contract.json"
SQLITE_QOS = ROOT / "artifacts" / "validation" / "qos_sqlite_hero_bundle" / "qos_sqlite_hero_bundle.json"
WORKLOAD_MATRIX = ROOT / "artifacts" / "validation" / "workload_diversity_matrix" / "workload_diversity_matrix.json"
MODEL_CACHE = ROOT / "artifacts" / "validation" / "model_cache_manifest_workload_ext" / "model_cache_manifest_workload.json"
SECURE_LOG = ROOT / "artifacts" / "validation" / "secure_inference_log_macro_ext" / "secure_inference_log_macro_smoke.json"
TENSORRT = ROOT / "artifacts" / "reports" / "tensorrt_ci_report" / "tensorrt_ci_report.json"
TENSORRT_SCOPE = ROOT / "artifacts" / "validation" / "tensorrt_yolo_scope_closeout" / "tensorrt_yolo_scope_closeout.json"
EDGE_SUITE = ROOT / "artifacts" / "validation" / "edge_data_intensive_suite" / "edge_data_intensive_suite.json"
EDGE_BASELINE_MATRIX = ROOT / "artifacts" / "validation" / "edge_baseline_matrix" / "edge_baseline_matrix.json"
EDGE_OPENCV_LATENCY_480 = ROOT / "artifacts" / "validation" / "edge_opencv_latency_480" / "edge_baseline_matrix.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def qos_mode(payload: dict[str, Any], mode: str) -> dict[str, Any]:
    for row in payload.get("modes", []):
        if row.get("mode") == mode:
            return row
    raise KeyError(mode)


def frozen_p99_ms() -> float:
    payload = load_json(FROZEN)
    return float(payload["warm_cache_summary"]["metrics"]["latency_p99_us"]["median"]) / 1000.0


def tensor_p99_ms() -> float:
    payload = load_json(TENSORRT)
    rows = {row.get("mode_label"): row for row in payload.get("rows", [])}
    adaptive = rows.get("adaptive") or {}
    values = [
        float(trial["p99_ms"])
        for trial in adaptive.get("trial_summaries", [])
        if trial.get("p99_ms") is not None
    ]
    return statistics.median(values) if values else 0.0


def tensorrt_p99_rows() -> list[dict[str, Any]]:
    payload = load_json(TENSORRT_SCOPE)
    summaries = payload["traces"][0]["mode_summaries"]
    order = [
        ("inference_only", "Infer\nonly"),
        ("cpu_only", "CPU\npressure"),
        ("adaptive", "Adaptive"),
        ("gpu_only", "GPU\npressure"),
    ]
    rows = []
    for key, label in order:
        mode = f"yolov8:{key}"
        summary = summaries[mode]
        rows.append({
            "label": label,
            "p99_ms": float(summary["p99_median_ms"]),
            "samples": int(summary["sample_count_total"]),
        })
    return rows


def workload_rows() -> list[dict[str, Any]]:
    qos = load_json(SQLITE_QOS)
    model = load_json(MODEL_CACHE)
    slog = load_json(SECURE_LOG)
    edge = load_json(EDGE_SUITE)
    matrix = load_json(WORKLOAD_MATRIX)
    dbm = next(row for row in matrix["rows"] if row["row_id"] == "dbm_dumb_tpm_stale_snapshot")
    wal = next(row for row in matrix["rows"] if row["row_id"] == "sqlite_wal_full_retained_samples")

    rows = [
        {
            "label": "fio\n4 KiB",
            "domain": "FS cost",
            "kind": "measured",
            "value": frozen_p99_ms(),
            "metric": "p99 ms",
            "note": "18.14 MiB/s",
            "color": "#5f6b7a",
        },
    ]
    edge_colors = {
        "gstreamer_multimedia_frame_ingest": "#2f7f7f",
        "ffmpeg_svt_av1_video_encode": "#8f5b2d",
        "opencv_frame_archive": "#4c78a8",
        "mcap_sensor_bag": "#6b8e23",
        "feature_vector_spill": "#c44e52",
    }
    edge_labels = {
        "gstreamer_multimedia_frame_ingest": "GStreamer\nframes",
        "ffmpeg_svt_av1_video_encode": "SVT-AV1\nencode",
        "opencv_frame_archive": "OpenCV\narchive",
        "mcap_sensor_bag": "MCAP\nsensor bag",
        "feature_vector_spill": "Vector\nspill",
    }
    edge_domains = {
        "gstreamer_multimedia_frame_ingest": "Video ingest",
        "ffmpeg_svt_av1_video_encode": "Video encode",
        "opencv_frame_archive": "Vision archive",
        "mcap_sensor_bag": "Sensor bag",
        "feature_vector_spill": "Vector spill",
    }
    for workload in edge.get("workloads", []):
        wid = workload["workload"]
        rows.append({
            "label": edge_labels.get(wid, wid.replace("_", "\n")),
            "domain": edge_domains.get(wid, "Edge data"),
            "kind": "measured",
            "value": float(workload["throughput_mib_s"]),
            "metric": "MiB/s",
            "note": f"{float(workload['summary']['total_mib']):.1f} MiB",
            "color": edge_colors.get(wid, "#555555"),
        })
    rows.extend([
        {
            "label": "SQLite\nDELETE/FULL",
            "domain": "DB QoS",
            "kind": "measured",
            "value": float(qos_mode(qos, "aegis_policy")["foreground"]["p99_ms"]),
            "metric": "p99 ms",
            "note": "QoS",
            "color": "#365f9c",
        },
        {
            "label": "Model-cache\nmanifest",
            "domain": "Object cache",
            "kind": "measured",
            "value": float(model["publish"]["summary"]["publish_latency"]["p99_us"]) / 1000.0,
            "metric": "p99 ms",
            "note": f"{int(model['publish']['summary']['objects'])} objs",
            "color": "#2e8b57",
        },
        {
            "label": "Secure\nappend log",
            "domain": "Append log",
            "kind": "measured",
            "value": float(slog["append"]["summary"]["durable_append_latency"]["p99_us"]) / 1000.0,
            "metric": "p99 ms",
            "note": f"{int(slog['append']['summary']['records'])} rec",
            "color": "#b5651d",
        },
        {
            "label": "TensorRT\nco-run",
            "domain": "YOLO co-run",
            "kind": "physical co-run",
            "value": tensor_p99_ms(),
            "metric": "p99 ms",
            "note": "YOLO p99",
            "color": "#7a3db8",
        },
        {
            "label": "SQLite\nWAL/FULL",
            "domain": "DB recovery",
            "kind": "recovery",
            "value": float(wal["metrics"]["wal_full_rows"]),
            "metric": "rows",
            "note": "oracle",
            "color": "#e0a33a",
        },
        {
            "label": "dbm.dumb\nKV",
            "domain": "KV replay",
            "kind": "recovery",
            "value": float(dbm["metrics"]["advanced_row_count"]),
            "metric": "rows",
            "note": str(dbm["metrics"]["replay_verdict"]).replace("_", " "),
            "color": "#197278",
        },
    ])
    return rows


def baseline_matrix() -> dict[str, Any]:
    payload = load_json(EDGE_BASELINE_MATRIX)
    if EDGE_OPENCV_LATENCY_480.exists():
        opencv_payload = load_json(EDGE_OPENCV_LATENCY_480)
        opencv_row = (
            opencv_payload.get("comparison", {})
            .get("matrix", {})
            .get("opencv_frame_archive")
        )
        if opencv_row:
            for mode, values in opencv_row.items():
                target = (
                    payload.get("comparison", {})
                    .get("matrix", {})
                    .get("opencv_frame_archive", {})
                    .get(mode)
                )
                if target is not None:
                    target["throughput_mib_s"] = values["throughput_mib_s"]
                    target["latency_p99_or_wall_ms"] = values["latency_p99_or_wall_ms"]
                    target["latency_sample_count"] = values.get("files", 480)
    return payload


def short_workload_label(workload: str) -> str:
    return {
        "gstreamer_multimedia_frame_ingest": "Gst",
        "ffmpeg_svt_av1_video_encode": "SVT",
        "opencv_frame_archive": "OpenCV",
        "mcap_sensor_bag": "MCAP",
        "feature_vector_spill": "Vec",
    }.get(workload, workload[:6])


def plot_baseline_grouped(ax: plt.Axes, metric: str, ylabel: str, lower_better: bool) -> None:
    payload = baseline_matrix()["comparison"]
    modes = payload["modes"]
    workloads = payload["workloads"]
    matrix = payload["matrix"]
    colors = {
        "plaintext": "#6f7782",
        "gocryptfs": "#3b6fb6",
        "dmcrypt": "#3b8b6d",
        "aegisq": "#c44e52",
    }
    x = np.arange(len(workloads))
    width = 0.18
    offsets = (np.arange(len(modes)) - (len(modes) - 1) / 2.0) * width
    for mode, offset in zip(modes, offsets):
        values = [float(matrix[w][mode][metric]) for w in workloads]
        ax.bar(x + offset, values, width=width, label=mode, color=colors.get(mode, "#555555"))
    ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, [short_workload_label(w) for w in workloads], rotation=0)
    ax.tick_params(axis="x", labelsize=5.8, length=0)
    ax.tick_params(axis="y", labelsize=5.8, length=2)
    ax.grid(axis="y", which="both", linestyle=":", linewidth=0.45, alpha=0.45)
    ax.text(0.02, 0.96, "lower is better" if lower_better else "higher is better",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2,
              frameon=False, fontsize=5.5, handlelength=1.0, columnspacing=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_workload(ax: plt.Axes) -> None:
    plot_baseline_grouped(ax, "throughput_mib_s", "MiB/s", lower_better=False)


def plot_latency(ax: plt.Axes) -> None:
    plot_baseline_grouped(ax, "latency_p99_or_wall_ms", "ms", lower_better=True)


def plot_tensorrt_corun(ax: plt.Axes) -> None:
    rows = tensorrt_p99_rows()
    labels = [row["label"] for row in rows]
    vals = [row["p99_ms"] for row in rows]
    colors = ["#6f7782", "#4c78a8", "#197278", "#c44e52"]
    bars = ax.bar(labels, vals, color=colors, width=0.64)
    ax.set_ylabel("YOLO p99 (ms)")
    ax.set_ylim(0, max(vals) * 1.22)
    ax.grid(axis="y", linestyle=":", linewidth=0.45, alpha=0.45)
    ax.tick_params(axis="x", labelsize=5.8, length=0)
    ax.tick_params(axis="y", labelsize=5.8, length=2)
    for bar, value in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.05,
                f"{value:.2f}", ha="center", va="bottom", fontsize=5.7)
    ax.text(0.02, 0.96, "lower is better", transform=ax.transAxes,
            ha="left", va="top", fontsize=5.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_taxonomy(ax: plt.Axes) -> None:
    rows = workload_rows()
    domains = ["FS", "Video", "Encode", "Vision", "Sensor", "Vector", "DB", "KV", "Obj", "Log", "Infer"]
    labels = [row["label"].replace("\n", " ") for row in rows]
    matrix = np.zeros((len(rows), len(domains)))
    mapping = {
        "FS cost": ["FS"],
        "Video ingest": ["Video"],
        "Video encode": ["Encode"],
        "Vision archive": ["Vision"],
        "Sensor bag": ["Sensor"],
        "Vector spill": ["Vector"],
        "DB QoS": ["DB"],
        "Object cache": ["Obj"],
        "Append log": ["Log"],
        "YOLO co-run": ["Infer"],
        "DB recovery": ["DB"],
        "KV replay": ["KV"],
    }
    for i, row in enumerate(rows):
        for domain in mapping[row["domain"]]:
            matrix[i, domains.index(domain)] = 1.0
    ax.imshow(matrix, cmap=plt.cm.Greens, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(domains)), domains, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.tick_params(axis="both", labelsize=5.3, length=0)
    for i in range(len(rows)):
        for j in range(len(domains)):
            ax.text(j, i, "yes" if matrix[i, j] else "",
                    ha="center", va="center", fontsize=4.5,
                    color="white" if matrix[i, j] else "#12351f")
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_boundary(ax: plt.Axes) -> None:
    rows = workload_rows()
    buckets = ["measured", "recovery", "physical co-run", "scoped-out"]
    counts = {bucket: 0 for bucket in buckets}
    for row in rows:
        counts[row["kind"]] += 1
    counts["scoped-out"] = 3
    labels = ["measured\nworkloads", "recovery\noracle", "inference\nco-run", "scoped\nout"]
    vals = [counts[bucket] for bucket in buckets]
    colors = ["#365f9c", "#197278", "#7a3db8", "#8a8f98"]
    bars = ax.bar(labels, vals, color=colors, width=0.62)
    ax.set_ylabel("Workload classes")
    ax.set_ylim(0, max(vals) + 1.2)
    ax.tick_params(axis="x", labelsize=6.2, length=2)
    ax.tick_params(axis="y", labelsize=6.5, length=2)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.45)
    for bar, value in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.10,
                str(value), ha="center", va="bottom", fontsize=6.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_panel(path: Path, plotter, size: tuple[float, float]) -> None:
    fig, ax = plt.subplots(figsize=size)
    plotter(ax)
    fig.tight_layout(pad=0.2)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    plt.rcParams.update({"font.size": 7.0, "pdf.fonttype": 42, "ps.fonttype": 42})
    save_panel(PANEL_WORKLOAD, plot_workload, (3.45, 1.35))
    save_panel(PANEL_LATENCY, plot_latency, (3.45, 1.35))
    save_panel(PANEL_TENSORRT, plot_tensorrt_corun, (2.45, 1.30))
    save_panel(PANEL_TAXONOMY, plot_taxonomy, (3.05, 1.92))
    save_panel(PANEL_BOUNDARY, plot_boundary, (2.45, 1.82))
    print(str(PANEL_WORKLOAD))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
