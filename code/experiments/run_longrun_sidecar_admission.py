#!/usr/bin/env python3
"""Long-run sidecar growth and admission-consistency probes.

This harness deliberately stays inside the current paper scope.  It does not
measure fscrypt and does not claim physical power-loss behavior.  It adds two
review-driven rows that can run on the existing Jetson setup:

* same-block overwrite growth in AEGIS-Q data/journal sidecars, including
  unlink reclaim;
* deterministic long-run admission consistency under randomized slack, queue,
  telemetry, and batch-size inputs.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPERIMENTS = Path(__file__).resolve().parent
ROOT = EXPERIMENTS.parents[1]
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

import run_frozen_aegisq_contract as aegisq  # noqa: E402

PQC_FUSE = ROOT / "build" / "pqc_fuse"
DEFAULT_OUT = ROOT / "artifacts" / "validation" / "longrun_sidecar_admission"

REASON_AI_QOS_EXHAUSTED = 0x02
REASON_QUEUE_PRESSURE = 0x04
REASON_DEADLINE_ELAPSED = 0x08
REASON_SIZE_TOO_SMALL = 0x10
REASON_COHERENCE_RISK = 0x20
REASON_GPU_ELIGIBLE = 0x01
REASON_STALE_TELEMETRY = 0x80


@dataclass(frozen=True)
class AdmissionCase:
    index: int
    bytes_total: int
    budget_ns: int
    cpu_q: int
    gpu_q: int
    batch_age_ns: int
    deadline_ns: int
    mem_bw: float
    tensor_core: float
    cpu_load: float
    gpu_load: float
    uma_cost_ns: int
    stale_sleep_us: int
    stale_after_ns: int


def relpath(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def sidecar_class(path: Path) -> str:
    name = path.name
    if name.endswith(".pqcdata"):
        return "data_sidecar"
    if name.endswith(".pqcmeta"):
        return "journal_sidecar"
    if name.endswith(".pqcepoch"):
        return "epoch_log"
    if name == ".pqc_kdf":
        return "kdf_metadata"
    return "marker_or_aux"


def storage_footprint(storage_dir: Path) -> dict[str, Any]:
    by_class: dict[str, int] = {
        "data_sidecar": 0,
        "journal_sidecar": 0,
        "epoch_log": 0,
        "kdf_metadata": 0,
        "marker_or_aux": 0,
        "xattr_bytes": 0,
    }
    file_count = 0
    for path in storage_dir.rglob("*"):
        if not path.is_file():
            continue
        file_count += 1
        by_class[sidecar_class(path)] += path.stat().st_size
        try:
            for name in os.listxattr(path):
                try:
                    by_class["xattr_bytes"] += len(os.getxattr(path, name))
                except OSError:
                    pass
        except OSError:
            pass
    total = sum(value for key, value in by_class.items() if key != "xattr_bytes")
    return {
        "file_count": file_count,
        "bytes_by_class": by_class,
        "total_file_bytes": total,
        "total_with_xattrs_bytes": total + by_class["xattr_bytes"],
        "data_journal_sidecar_bytes": by_class["data_sidecar"] + by_class["journal_sidecar"],
    }


def write_fsync(path: Path, data: bytes, offset: int = 0) -> float:
    start = time.monotonic()
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.pwrite(fd, data, offset)
        os.fsync(fd)
    finally:
        os.close(fd)
    return time.monotonic() - start


def run_sidecar_growth(args: argparse.Namespace, work_root: Path, out_dir: Path) -> dict[str, Any]:
    case_root = work_root / "sidecar_growth"
    storage = case_root / "storage"
    mount = case_root / "mnt"
    storage.mkdir(parents=True, exist_ok=True)
    mount.mkdir(parents=True, exist_ok=True)
    case_out = out_dir / "sidecar_growth"
    case_out.mkdir(parents=True, exist_ok=True)

    payload_base = bytearray((b"AEGISQ-LONGRUN-SIDECAR" * 256)[: args.block_size])
    samples: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    handle = aegisq.start_fuse(storage, mount, case_out, args.password, {
        "PQC_KEY_ROTATION_INTERVAL_S": "0",
        "PQC_ENABLE_QOS_THROTTLE_ON_WRITE": "0",
    })
    target = mount / "longrun" / "overwrite.dat"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        for i in range(args.sidecar_iterations + 1):
            payload = bytes((byte + i) & 0xFF for byte in payload_base)
            wall_s = write_fsync(target, payload)
            if i > 0:
                latencies_ms.append(wall_s * 1000.0)
            if i == 0 or i % args.sidecar_sample_every == 0 or i == args.sidecar_iterations:
                fp = storage_footprint(storage)
                samples.append({
                    "iteration": i,
                    "wall_ms": wall_s * 1000.0,
                    "footprint": fp,
                    "data_sidecar_bytes": fp["bytes_by_class"]["data_sidecar"],
                    "journal_sidecar_bytes": fp["bytes_by_class"]["journal_sidecar"],
                    "total_file_bytes": fp["total_file_bytes"],
                })
        final_before_unlink = storage_footprint(storage)
        target.unlink()
        # Flush the parent directory so unlink-side cleanup has crossed the
        # same mounted publication boundary as ordinary namespace updates.
        dir_fd = os.open(str(target.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
        after_unlink = storage_footprint(storage)
    finally:
        cleanup = aegisq.stop_fuse(handle, mount, case_out)

    first = samples[0]
    last = samples[-1]
    growth_data = last["data_sidecar_bytes"] - first["data_sidecar_bytes"]
    growth_journal = last["journal_sidecar_bytes"] - first["journal_sidecar_bytes"]
    per_overwrite_data = growth_data / max(args.sidecar_iterations, 1)
    per_overwrite_journal = growth_journal / max(args.sidecar_iterations, 1)
    reclaim_numer = (
        final_before_unlink["data_journal_sidecar_bytes"]
        - after_unlink["data_journal_sidecar_bytes"]
    )
    reclaim_denom = max(final_before_unlink["data_journal_sidecar_bytes"], 1)
    return {
        "iterations": args.sidecar_iterations,
        "block_size": args.block_size,
        "sample_every": args.sidecar_sample_every,
        "samples": samples,
        "latency_ms": {
            "median": statistics.median(latencies_ms) if latencies_ms else None,
            "p95": percentile(latencies_ms, 0.95),
            "p99": percentile(latencies_ms, 0.99),
        },
        "growth": {
            "data_sidecar_bytes": growth_data,
            "journal_sidecar_bytes": growth_journal,
            "data_sidecar_bytes_per_overwrite": per_overwrite_data,
            "journal_sidecar_bytes_per_overwrite": per_overwrite_journal,
            "data_journal_bytes_per_overwrite": (
                (growth_data + growth_journal) / max(args.sidecar_iterations, 1)
            ),
        },
        "reclaim": {
            "before_unlink": final_before_unlink,
            "after_unlink": after_unlink,
            "data_journal_reclaimed_bytes": reclaim_numer,
            "data_journal_reclaimed_pct": 100.0 * reclaim_numer / reclaim_denom,
        },
        "cleanup": cleanup,
    }


def percentile(samples: list[float], q: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return ordered[index]


def parse_summary(stdout: str) -> dict[str, Any] | None:
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    return None


def parse_trace(path: Path) -> dict[str, Any] | None:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            rows.append(json.loads(line))
    return rows[-1] if rows else None


def admission_oracle(case: AdmissionCase) -> tuple[str, int]:
    service_ns = 300_000
    gpu_min_bytes = 131_072
    deadline_margin_ns = 100_000
    queue_threshold = 0.8
    if case.bytes_total < gpu_min_bytes:
        return "CPU", REASON_SIZE_TOO_SMALL
    if case.batch_age_ns > case.deadline_ns:
        return "CPU", REASON_DEADLINE_ELAPSED
    if case.stale_sleep_us * 1000 > case.stale_after_ns:
        return "CPU", REASON_STALE_TELEMETRY
    if case.budget_ns < service_ns:
        return "CPU", REASON_AI_QOS_EXHAUSTED
    if case.mem_bw > 0.70 and case.tensor_core < 0.30:
        return "CPU", REASON_AI_QOS_EXHAUSTED
    if case.uma_cost_ns > deadline_margin_ns:
        return "CPU", REASON_COHERENCE_RISK
    threshold = queue_threshold
    if case.tensor_core >= 0.30 and case.mem_bw <= 0.60:
        threshold *= 1.5
    cpu_pressure = case.cpu_q + case.cpu_load * 10.0
    gpu_pressure = case.gpu_q + case.gpu_load * 5.0
    if gpu_pressure < cpu_pressure * threshold:
        return "GPU", REASON_QUEUE_PRESSURE
    return "CPU", REASON_GPU_ELIGIBLE


def generate_admission_cases(count: int, seed: int) -> list[AdmissionCase]:
    rng = random.Random(seed)
    rows: list[AdmissionCase] = []
    bytes_choices = [4096, 65536, 131072, 262144, 524288]
    budget_choices = [0, 150000, 299999, 300000, 600000, 2000000, 8000000]
    for i in range(count):
        stale = (i % 19 == 0)
        rows.append(AdmissionCase(
            index=i,
            bytes_total=rng.choice(bytes_choices),
            budget_ns=rng.choice(budget_choices),
            cpu_q=rng.randint(0, 6),
            gpu_q=rng.randint(0, 6),
            batch_age_ns=rng.choice([0, 1000000, 5000000, 12000000]),
            deadline_ns=rng.choice([3000000, 10000000]),
            mem_bw=round(rng.random(), 4),
            tensor_core=round(rng.random(), 4),
            cpu_load=round(rng.random(), 4),
            gpu_load=round(rng.random(), 4),
            uma_cost_ns=rng.choice([0, 25000, 90000, 150000]),
            stale_sleep_us=2000 if stale else 0,
            stale_after_ns=1000 if stale else 250000000,
        ))
    return rows


def run_admission_case(case: AdmissionCase, out_dir: Path) -> dict[str, Any]:
    case_dir = out_dir / f"sample_{case.index:04d}"
    case_dir.mkdir(parents=True, exist_ok=True)
    trace = case_dir / "admission_trace.jsonl"
    env = os.environ.copy()
    env.update({
        "PQC_ADMISSION_TRACE_PATH": str(trace),
        "PQC_ADMISSION_SMOKE_BYTES": str(case.bytes_total),
        "PQC_ADMISSION_SMOKE_AI_BUDGET_NS": str(case.budget_ns),
        "PQC_ADMISSION_SMOKE_CPU_QUEUE_DEPTH": str(case.cpu_q),
        "PQC_ADMISSION_SMOKE_GPU_QUEUE_DEPTH": str(case.gpu_q),
        "PQC_ADMISSION_SMOKE_BATCH_AGE_NS": str(case.batch_age_ns),
        "PQC_ADMISSION_SMOKE_DEADLINE_NS": str(case.deadline_ns),
        "PQC_TELEMETRY_MEM_BANDWIDTH": f"{case.mem_bw:.4f}",
        "PQC_TELEMETRY_TENSOR_CORE": f"{case.tensor_core:.4f}",
        "PQC_ADMISSION_SMOKE_CPU_LOAD": f"{case.cpu_load:.4f}",
        "PQC_ADMISSION_SMOKE_GPU_LOAD": f"{case.gpu_load:.4f}",
        "PQC_ADMISSION_SMOKE_UMA_COST_NS": str(case.uma_cost_ns),
        "PQC_ADMISSION_SMOKE_STALE_SLEEP_US": str(case.stale_sleep_us),
        "PQC_PRODUCER_SLACK_STALE_NS": str(case.stale_after_ns),
    })
    proc = subprocess.run(
        [str(PQC_FUSE), "--admission-telemetry-smoke"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    (case_dir / "stdout.txt").write_text(proc.stdout, encoding="utf-8")
    (case_dir / "stderr.txt").write_text(proc.stderr, encoding="utf-8")
    summary = parse_summary(proc.stdout) or {}
    trace_row = parse_trace(trace) or {}
    expected_target, expected_reason = admission_oracle(case)
    actual_target = summary.get("chosen_target") or trace_row.get("chosen_target")
    decision_reason = int(summary.get("decision_reason", trace_row.get("decision_reason", 0)) or 0)
    mismatch = actual_target != expected_target
    false_positive = expected_target == "CPU" and actual_target == "GPU"
    false_negative = expected_target == "GPU" and actual_target == "CPU"
    reason_match = bool(decision_reason & expected_reason)
    return {
        "index": case.index,
        "input": case.__dict__,
        "returncode": proc.returncode,
        "expected_target": expected_target,
        "expected_reason": expected_reason,
        "actual_target": actual_target,
        "decision_reason": decision_reason,
        "reason_match": reason_match,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "mismatch": mismatch,
        "trace": relpath(trace),
        "stdout": relpath(case_dir / "stdout.txt"),
        "stderr": relpath(case_dir / "stderr.txt"),
    }


def run_admission_longrun(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    case_out = out_dir / "admission_longrun"
    if case_out.exists():
        shutil.rmtree(case_out)
    case_out.mkdir(parents=True, exist_ok=True)
    rows = [run_admission_case(case, case_out) for case in generate_admission_cases(args.admission_samples, args.seed)]
    counts: dict[str, int] = {}
    expected_counts: dict[str, int] = {}
    reason_mismatches = 0
    for row in rows:
        counts[row["actual_target"]] = counts.get(row["actual_target"], 0) + 1
        expected_counts[row["expected_target"]] = expected_counts.get(row["expected_target"], 0) + 1
        if not row["reason_match"]:
            reason_mismatches += 1
    fp = sum(1 for row in rows if row["false_positive"])
    fn = sum(1 for row in rows if row["false_negative"])
    mismatches = sum(1 for row in rows if row["mismatch"])
    return {
        "samples": args.admission_samples,
        "seed": args.seed,
        "actual_target_counts": counts,
        "expected_target_counts": expected_counts,
        "mismatches": mismatches,
        "false_positives": fp,
        "false_negatives": fn,
        "reason_mismatches": reason_mismatches,
        "false_positive_rate": fp / max(len(rows), 1),
        "false_negative_rate": fn / max(len(rows), 1),
        "mismatch_rate": mismatches / max(len(rows), 1),
        "rows": rows,
    }


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    side = payload["sidecar_growth"]
    adm = payload["admission_longrun"]
    growth = side["growth"]
    reclaim = side["reclaim"]
    lines = [
        "# Long-run Sidecar and Admission Probe",
        "",
        f"- Overall pass: `{str(payload['overall_pass']).lower()}`",
        f"- Timestamp: `{payload['timestamp_utc']}`",
        "",
        "## Sidecar Growth",
        "",
        f"- Same-block overwrites: `{side['iterations']}`",
        f"- Block size: `{side['block_size']}` bytes",
        f"- Data sidecar growth per overwrite: `{growth['data_sidecar_bytes_per_overwrite']:.1f}` bytes",
        f"- Journal sidecar growth per overwrite: `{growth['journal_sidecar_bytes_per_overwrite']:.1f}` bytes",
        f"- Data+journal growth per overwrite: `{growth['data_journal_bytes_per_overwrite']:.1f}` bytes",
        f"- Median overwrite+fsync latency: `{side['latency_ms']['median']:.3f}` ms",
        f"- p99 overwrite+fsync latency: `{side['latency_ms']['p99']:.3f}` ms",
        f"- Data+journal reclaimed after unlink: `{reclaim['data_journal_reclaimed_pct']:.2f}`%",
        "",
        "## Admission Long-run",
        "",
        f"- Samples: `{adm['samples']}`",
        f"- Expected targets: `{adm['expected_target_counts']}`",
        f"- Actual targets: `{adm['actual_target_counts']}`",
        f"- False positives: `{adm['false_positives']}`",
        f"- False negatives: `{adm['false_negatives']}`",
        f"- Reason mismatches: `{adm['reason_mismatches']}`",
        "",
        "## Scope",
        "",
        "- This is a mounted overwrite/reclaim stress row and admission-interface long-run row.",
        "- It is not fscrypt evidence, not online compaction, and not physical power-loss evidence.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--password", default=os.environ.get("PQC_MASTER_PASSWORD", "aegisq-validation-password"))
    parser.add_argument("--sidecar-iterations", type=int, default=512)
    parser.add_argument("--sidecar-sample-every", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=4096)
    parser.add_argument("--admission-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260703)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not PQC_FUSE.exists():
        raise SystemExit(f"missing {PQC_FUSE}; run cmake --build build first")
    out_dir = args.out if args.out.is_absolute() else ROOT / args.out
    if out_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"{out_dir} exists; pass --overwrite")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="aegisq-longrun-") as td:
        work_root = Path(td)
        sidecar = run_sidecar_growth(args, work_root, out_dir)
    admission = run_admission_longrun(args, out_dir)
    overall_pass = (
        admission["false_positives"] == 0
        and admission["false_negatives"] == 0
        and admission["reason_mismatches"] == 0
        and sidecar["growth"]["data_sidecar_bytes_per_overwrite"] > 0
        and sidecar["reclaim"]["data_journal_reclaimed_pct"] >= 99.0
    )
    payload = {
        "artifact": "longrun_sidecar_admission",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "overall_pass": overall_pass,
        "scope": (
            "same-block overwrite sidecar growth, unlink reclaim, and "
            "admission-interface long-run consistency; not fscrypt, online "
            "compaction, or physical power-loss evidence"
        ),
        "sidecar_growth": sidecar,
        "admission_longrun": admission,
    }
    json_path = out_dir / "longrun_sidecar_admission.json"
    md_path = out_dir / "longrun_sidecar_admission.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(payload, md_path)
    print(json.dumps({
        "overall_pass": overall_pass,
        "json": relpath(json_path),
        "markdown": relpath(md_path),
        "sidecar_bytes_per_overwrite": sidecar["growth"]["data_journal_bytes_per_overwrite"],
        "admission_false_positives": admission["false_positives"],
        "admission_false_negatives": admission["false_negatives"],
    }, indent=2, sort_keys=True))
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
