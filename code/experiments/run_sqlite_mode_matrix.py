#!/usr/bin/env python3
"""Run a compact SQLite durability-mode matrix on the mounted AEGIS-Q path.

This is not the QoS hero experiment.  It exists to keep the paper from relying
on one SQLite configuration when it discusses database-like edge state.  Each
row uses a fresh AEGIS-Q FUSE mount, preloads a small or large table, then times
single-connection transactions under DELETE/WAL and FULL/NORMAL durability
settings.  WAL rows use exclusive locking to stay within the paper's
single-process mounted-file envelope rather than claiming shared mmap/WAL
semantics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import shutil
import signal
import sqlite3
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
FUSE_BIN = ROOT / "build" / "pqc_fuse"
DEFAULT_OUT = ROOT / "artifacts" / "validation" / "sqlite_mode_matrix"
DEFAULT_FIGURE = ROOT / "Paper" / "Figures" / "fig_sqlite_mode_matrix.pdf"


@dataclass(frozen=True)
class MatrixRow:
    journal_mode: str
    synchronous: str
    size_label: str
    preload_rows: int


def relpath(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty percentile input")
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fusermount_command() -> str:
    for name in ("fusermount3", "fusermount"):
        if shutil.which(name):
            return name
    return "fusermount3"


@dataclass
class FuseHandle:
    proc: subprocess.Popen[bytes]
    stdout: Any
    stderr: Any


def start_fuse(storage_dir: Path, mount_dir: Path, run_dir: Path) -> FuseHandle:
    logs = run_dir / "mount_logs"
    logs.mkdir(parents=True, exist_ok=True)
    stdout = (logs / "pqc_fuse.stdout.txt").open("wb")
    stderr = (logs / "pqc_fuse.stderr.txt").open("wb")
    env = os.environ.copy()
    env.update({
        "PQC_MASTER_PASSWORD": "sqlite-mode-matrix-password",
        "PQC_FRESHNESS_ANCHOR_BACKEND": "file",
        "PQC_FRESHNESS_ANCHOR_PATH": str(run_dir / "anchor.bin"),
        "PQC_KEY_ROTATION_INTERVAL_S": "0",
        "PQC_ENABLE_QOS_THROTTLE_ON_WRITE": "0",
    })
    proc = subprocess.Popen(
        [str(FUSE_BIN), str(storage_dir), str(mount_dir), "-f"],
        cwd=ROOT,
        env=env,
        stdout=stdout,
        stderr=stderr,
    )
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if subprocess.run(["mountpoint", "-q", str(mount_dir)], check=False).returncode == 0:
            return FuseHandle(proc=proc, stdout=stdout, stderr=stderr)
        if proc.poll() is not None:
            stdout.close()
            stderr.close()
            raise RuntimeError(f"FUSE exited before mount: rc={proc.returncode}")
        time.sleep(0.05)
    stdout.close()
    stderr.close()
    raise TimeoutError("timed out waiting for FUSE mount")


def stop_fuse(handle: FuseHandle | None, mount_dir: Path) -> None:
    subprocess.run(
        [fusermount_command(), "-u", str(mount_dir)],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if handle is None:
        return
    if handle.proc.poll() is None:
        handle.proc.send_signal(signal.SIGINT)
        try:
            handle.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            handle.proc.kill()
            handle.proc.wait(timeout=5)
    handle.stdout.close()
    handle.stderr.close()


def set_latency_class(path: Path) -> None:
    try:
        os.setxattr(path, b"user.pqc_qos_class", b"latency")
    except OSError:
        pass


def sqlite_workload(db_path: Path, row: MatrixRow, transactions: int,
                    payload_bytes: int, seed: int) -> dict[str, Any]:
    db_path.touch(exist_ok=True)
    set_latency_class(db_path)
    rng = random.Random(seed)
    payload = os.urandom(payload_bytes)
    lat_ms: list[float] = []
    pragma_rows: dict[str, Any] = {}
    t_start = time.perf_counter_ns()
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        conn.execute("PRAGMA locking_mode=EXCLUSIVE")
        pragma_rows["locking_mode"] = conn.execute("PRAGMA locking_mode").fetchone()[0]
        pragma_rows["journal_mode_requested"] = row.journal_mode
        pragma_rows["journal_mode_effective"] = conn.execute(
            f"PRAGMA journal_mode={row.journal_mode}"
        ).fetchone()[0]
        conn.execute(f"PRAGMA synchronous={row.synchronous}")
        pragma_rows["synchronous_requested"] = row.synchronous
        pragma_rows["synchronous_effective"] = conn.execute("PRAGMA synchronous").fetchone()[0]
        conn.execute("PRAGMA wal_autocheckpoint=64")
        conn.execute("CREATE TABLE kv(k INTEGER PRIMARY KEY, v BLOB NOT NULL)")
        conn.execute("CREATE TABLE audit(i INTEGER PRIMARY KEY, k INTEGER, v BLOB NOT NULL)")
        with conn:
            conn.executemany(
                "INSERT INTO kv(k, v) VALUES (?, ?)",
                ((idx, payload) for idx in range(row.preload_rows)),
            )
        for txn in range(transactions):
            key = rng.randrange(row.preload_rows)
            value = hashlib.sha256(payload + txn.to_bytes(8, "little")).digest()
            before = time.perf_counter_ns()
            with conn:
                conn.execute("UPDATE kv SET v=? WHERE k=?", (value, key))
                conn.execute("INSERT INTO audit(i, k, v) VALUES (?, ?, ?)", (txn, key, value))
            after = time.perf_counter_ns()
            lat_ms.append((after - before) / 1_000_000.0)
        if str(pragma_rows["journal_mode_effective"]).lower() == "wal":
            pragma_rows["wal_checkpoint"] = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        row_count = conn.execute("SELECT COUNT(*) FROM audit").fetchone()[0]
    finally:
        conn.close()
    elapsed_s = max(1e-9, (time.perf_counter_ns() - t_start) / 1_000_000_000.0)
    files = {
        "db_bytes": db_path.stat().st_size if db_path.exists() else 0,
        "wal_bytes": db_path.with_suffix(db_path.suffix + "-wal").stat().st_size
        if db_path.with_suffix(db_path.suffix + "-wal").exists() else 0,
        "shm_bytes": db_path.with_suffix(db_path.suffix + "-shm").stat().st_size
        if db_path.with_suffix(db_path.suffix + "-shm").exists() else 0,
        "db_sha256": sha256_file(db_path),
    }
    return {
        "latency_ms": lat_ms,
        "p50_ms": percentile(lat_ms, 50),
        "p95_ms": percentile(lat_ms, 95),
        "p99_ms": percentile(lat_ms, 99),
        "max_ms": max(lat_ms),
        "mean_ms": statistics.mean(lat_ms),
        "transactions": transactions,
        "txn_per_s": transactions / elapsed_s,
        "elapsed_s": elapsed_s,
        "integrity_check": integrity,
        "audit_rows": row_count,
        "pragma": pragma_rows,
        "files": files,
    }


def run_one(row: MatrixRow, rep: int, args: argparse.Namespace) -> dict[str, Any]:
    run_dir = args.out_dir / f"{row.journal_mode.lower()}_{row.synchronous.lower()}_{row.size_label}" / f"rep_{rep:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aegisq_sqlite_mode_") as tmp_text:
        tmp = Path(tmp_text)
        storage = tmp / "storage"
        mount = tmp / "mount"
        storage.mkdir()
        mount.mkdir()
        handle: FuseHandle | None = None
        try:
            handle = start_fuse(storage, mount, run_dir)
            result = sqlite_workload(
                mount / "mode_matrix.db",
                row,
                args.transactions,
                args.payload_bytes,
                seed=args.seed + rep + row.preload_rows,
            )
            result["acceptable"] = (
                result["integrity_check"] == "ok" and
                result["audit_rows"] == args.transactions and
                str(result["pragma"]["journal_mode_effective"]).lower() == row.journal_mode.lower()
            )
            result["error"] = None
        except Exception as exc:  # noqa: BLE001 - artifact should retain failures.
            result = {
                "acceptable": False,
                "error": repr(exc),
                "latency_ms": [],
                "p99_ms": None,
                "txn_per_s": None,
            }
        finally:
            stop_fuse(handle, mount)
        result["run_dir"] = relpath(run_dir)
        result["storage_remaining_files"] = sorted(str(path.relative_to(storage)) for path in storage.rglob("*"))
        return result


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["journal_mode"], row["synchronous"], row["size_label"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (journal, sync, size), items in sorted(groups.items()):
        p99 = [float(item["p99_ms"]) for item in items if item.get("p99_ms") is not None]
        txn_s = [float(item["txn_per_s"]) for item in items if item.get("txn_per_s") is not None]
        summary.append({
            "journal_mode": journal,
            "synchronous": sync,
            "size_label": size,
            "runs": len(items),
            "acceptable_runs": sum(1 for item in items if item.get("acceptable") is True),
            "median_p99_ms": statistics.median(p99) if p99 else None,
            "min_p99_ms": min(p99) if p99 else None,
            "max_p99_ms": max(p99) if p99 else None,
            "median_txn_per_s": statistics.median(txn_s) if txn_s else None,
            "min_txn_per_s": min(txn_s) if txn_s else None,
            "max_txn_per_s": max(txn_s) if txn_s else None,
        })
    return summary


def plot(summary: list[dict[str, Any]], figure_path: Path) -> dict[str, Any]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        return {"generated": False, "error": repr(exc)}
    configs = ["DELETE/FULL", "DELETE/NORMAL", "WAL/FULL", "WAL/NORMAL"]
    sizes = ["small", "large"]
    by_key = {
        (item["journal_mode"], item["synchronous"], item["size_label"]): item
        for item in summary
    }
    x = np.arange(len(configs))
    width = 0.36
    colors = {"small": "#31688e", "large": "#f28e2b"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.35))
    for offset, size in [(-width / 2, "small"), (width / 2, "large")]:
        p99 = []
        txns = []
        for cfg in configs:
            journal, sync = cfg.split("/")
            item = by_key[(journal, sync, size)]
            p99.append(item["median_p99_ms"])
            txns.append(item["median_txn_per_s"])
        axes[0].bar(x + offset, p99, width, label=size, color=colors[size])
        axes[1].bar(x + offset, txns, width, label=size, color=colors[size])
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(configs, rotation=18, ha="right")
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("p99 txn latency (ms)")
    axes[1].set_ylabel("transactions/s")
    axes[0].set_title("(a) Tail latency")
    axes[1].set_title("(b) Throughput")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout(pad=0.4)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)
    return {"generated": True, "path": relpath(figure_path)}


def write_outputs(payload: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sqlite_mode_matrix.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (out_dir / "sqlite_mode_matrix.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=[
            "journal_mode", "synchronous", "size_label", "runs", "acceptable_runs",
            "median_p99_ms", "min_p99_ms", "max_p99_ms",
            "median_txn_per_s", "min_txn_per_s", "max_txn_per_s",
        ])
        writer.writeheader()
        writer.writerows(payload["summary"])
    lines = [
        "# SQLite Mode Matrix",
        "",
        f"- Overall pass: `{str(payload['overall_pass']).lower()}`",
        f"- Repetitions per row: `{payload['parameters']['repetitions']}`",
        f"- Transactions per repetition: `{payload['parameters']['transactions']}`",
        "- Scope: single-process SQLite on mounted AEGIS-Q; not shared mmap/WAL or broad DBMS certification.",
        "",
        "| Mode | Size | Runs | p99 ms median | txn/s median |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in payload["summary"]:
        lines.append(
            f"| {item['journal_mode']}/{item['synchronous']} | {item['size_label']} | "
            f"{item['acceptable_runs']}/{item['runs']} | "
            f"{item['median_p99_ms']:.3f} | {item['median_txn_per_s']:.1f} |"
        )
    lines.append("")
    (out_dir / "sqlite_mode_matrix.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--transactions", type=int, default=96)
    parser.add_argument("--payload-bytes", type=int, default=256)
    parser.add_argument("--small-rows", type=int, default=256)
    parser.add_argument("--large-rows", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=424242)
    args = parser.parse_args()
    if not FUSE_BIN.exists():
        raise SystemExit(f"missing FUSE binary: {FUSE_BIN}")
    matrix = [
        MatrixRow(journal, sync, size, rows)
        for journal in ("DELETE", "WAL")
        for sync in ("FULL", "NORMAL")
        for size, rows in (("small", args.small_rows), ("large", args.large_rows))
    ]
    run_rows: list[dict[str, Any]] = []
    for row in matrix:
        for rep in range(args.repetitions):
            result = run_one(row, rep, args)
            result.update({
                "journal_mode": row.journal_mode,
                "synchronous": row.synchronous,
                "size_label": row.size_label,
                "preload_rows": row.preload_rows,
                "rep": rep,
            })
            run_rows.append(result)
    summary = summarize(run_rows)
    figure = plot(summary, args.figure)
    payload = {
        "artifact": "sqlite_mode_matrix",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": {
            "system": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "fuse_binary": relpath(FUSE_BIN),
        },
        "parameters": {
            "repetitions": args.repetitions,
            "transactions": args.transactions,
            "payload_bytes": args.payload_bytes,
            "small_rows": args.small_rows,
            "large_rows": args.large_rows,
            "journal_modes": ["DELETE", "WAL"],
            "synchronous_modes": ["FULL", "NORMAL"],
            "locking_mode": "EXCLUSIVE",
        },
        "scope": (
            "single-process SQLite durability-mode breadth on mounted AEGIS-Q; "
            "not shared mmap/msync, concurrent WAL, or broad database certification"
        ),
        "runs": run_rows,
        "summary": summary,
        "figure": figure,
        "overall_pass": all(item["acceptable_runs"] == item["runs"] for item in summary),
    }
    write_outputs(payload, args.out_dir)
    print(json.dumps({
        "overall_pass": payload["overall_pass"],
        "rows": len(summary),
        "runs": len(run_rows),
        "json": relpath(args.out_dir / "sqlite_mode_matrix.json"),
        "figure": figure,
    }, indent=2, sort_keys=True))
    return 0 if payload["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
