#!/usr/bin/env python3
"""Close out resource-footprint, telemetry-overhead, and read-contention gaps.

This harness deliberately stays small.  It reuses the final mounted AEGIS-Q
binary and measures only the reviewer-requested rows that are not covered by
the broader I/O matrix:

* steady-state daemon CPU/RSS plus storage sidecar footprint after representative
  mounted workloads;
* polling/check overhead for telemetry and low-pressure throttling;
* 4 KiB random-read behavior after remount validation, with and without a
  concurrent fdatasync writer.
"""

from __future__ import annotations

import argparse
import json
import os
import re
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
import run_io_resource_matrix as iom  # noqa: E402


DEFAULT_OUT = ROOT / "artifacts" / "validation" / "resource_contention_closeout"


@dataclass(frozen=True)
class MountCase:
    name: str
    description: str
    telemetry: bool = False
    throttle: bool = False
    pressure: float = 0.10
    poll_ms: int = 20


CASES = [
    MountCase("baseline_70_30", "70/30 4 KiB randrw without telemetry"),
    MountCase(
        "telemetry_poll_20ms",
        "70/30 4 KiB randrw with telemetry polling but no write throttle",
        telemetry=True,
        pressure=0.10,
        poll_ms=20,
    ),
    MountCase(
        "throttle_low_pressure",
        "70/30 4 KiB randrw with throttle path enabled below enter threshold",
        telemetry=True,
        throttle=True,
        pressure=0.10,
        poll_ms=20,
    ),
]


def relpath(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def write_telemetry(path: Path, pressure: float, budget_ns: int = 10_000_000,
                    queue_depth: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{pressure:.4f} 0.1000 {budget_ns:d} {queue_depth:d}\n",
                    encoding="utf-8")


def seed_file(path: Path, size_mib: int) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    block = (b"AEGISQ-RESOURCE-CONTENTION" * 65536)[:1024 * 1024]
    start = time.monotonic()
    with path.open("wb", buffering=0) as fp:
        for _ in range(size_mib):
            fp.write(block)
        os.fsync(fp.fileno())
    return {"path": relpath(path), "size_mib": size_mib, "wall_s": time.monotonic() - start}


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


def parse_scheduler_stats(log_text: str) -> dict[str, int] | None:
    match = re.search(
        r"Scheduler stats: submitted=(\d+) cpu=(\d+) gpu=(\d+) "
        r"bytes_cpu=(\d+) bytes_gpu=(\d+) migration_ns=(\d+)",
        log_text,
    )
    if not match:
        return None
    keys = ["submitted", "cpu", "gpu", "bytes_cpu", "bytes_gpu", "migration_ns"]
    return {key: int(value) for key, value in zip(keys, match.groups())}


def parse_latest_scheduler(out_dir: Path) -> dict[str, int] | None:
    texts = []
    for path in sorted((out_dir / "mount_logs").glob("pqc_fuse.stderr.txt")):
        try:
            texts.append(path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            pass
    for text in reversed(texts):
        stats = parse_scheduler_stats(text)
        if stats:
            return stats
    return None


def fio_70_30(path: Path, runtime_s: float, ramp_s: float) -> list[str]:
    return [
        "fio", "--name=resource_70_30", "--ioengine=psync", "--rw=randrw",
        "--rwmixread=70", "--bs=4k", "--direct=0", "--fdatasync=1",
        "--iodepth=1", "--numjobs=1", f"--filename={path}", "--time_based",
        f"--runtime={runtime_s:g}", f"--ramp_time={ramp_s:g}",
        "--output-format=json",
    ]


def fio_readonly(path: Path, runtime_s: float, ramp_s: float) -> list[str]:
    return [
        "fio", "--name=read_only", "--ioengine=psync", "--rw=randread",
        "--bs=4k", "--direct=0", "--iodepth=1", "--numjobs=1",
        f"--filename={path}", "--time_based", f"--runtime={runtime_s:g}",
        f"--ramp_time={ramp_s:g}", "--output-format=json",
    ]


def run_simple_fio(argv: list[str], out_path: Path, daemon_pid: int | None,
                   timeout_s: float, row: dict[str, Any]) -> dict[str, Any]:
    command = iom.run_fio_sampled(argv, out_path, daemon_pid, timeout_s)
    return iom.parse_fio(command, row)


def run_concurrent_reader_writer(read_file: Path, writer_dir: Path, out_path: Path,
                                 daemon_pid: int | None, runtime_s: float,
                                 ramp_s: float, timeout_s: float) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        "fio", "--output-format=json",
        "--name=reader", "--ioengine=psync", "--rw=randread", "--bs=4k",
        "--direct=0", "--iodepth=1", "--numjobs=1", f"--filename={read_file}",
        "--time_based", f"--runtime={runtime_s:g}", f"--ramp_time={ramp_s:g}",
        "--name=writer", "--ioengine=psync", "--rw=randwrite", "--bs=4k",
        "--direct=0", "--fdatasync=1", "--iodepth=1", "--numjobs=1",
        "--allow_file_create=0", "--overwrite=1",
        f"--filename={writer_dir / 'writer.dat'}",
        "--time_based", f"--runtime={runtime_s:g}", f"--ramp_time={ramp_s:g}",
    ]
    command = iom.run_fio_sampled(argv, out_path, daemon_pid, timeout_s)
    result = {
        "valid": False,
        "matrix": "read_contention",
        "fio_json": command.get("stdout_json"),
        "fio_stderr": command.get("stderr"),
        "daemon": command.get("daemon"),
        "returncode": command.get("returncode"),
        "timed_out": command.get("timed_out"),
        "wall_s": command.get("wall_s"),
    }
    if command.get("returncode") != 0 or command.get("timed_out"):
        result["error"] = "fio failed or timed out"
        return result
    try:
        payload = json.loads((ROOT / command["stdout_json"]).read_text(encoding="utf-8"))
        jobs = {job["jobname"]: job for job in payload["jobs"]}
        reader = jobs["reader"]["read"]
        writer = jobs["writer"]["write"]
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        result["error"] = f"fio parse failed: {exc}"
        return result
    reader_runtime_ms = max(float(reader.get("runtime", 0.0)), 1.0)
    writer_runtime_ms = max(float(writer.get("runtime", 0.0)), 1.0)
    result.update({
        "valid": True,
        "read_mib_s": float(reader.get("io_bytes", 0.0)) / (1024 * 1024) / (reader_runtime_ms / 1000.0),
        "write_mib_s": float(writer.get("io_bytes", 0.0)) / (1024 * 1024) / (writer_runtime_ms / 1000.0),
        "read_p99_us": iom.fio_pct_us(reader, "99.000000"),
        "write_p99_us": iom.fio_pct_us(writer, "99.000000"),
        "read_iops": float(reader.get("iops", 0.0)),
        "write_iops": float(writer.get("iops", 0.0)),
    })
    result["latency_p99_us"] = result["read_p99_us"]
    return result


def median(rows: list[dict[str, Any]], metric: str) -> float | None:
    samples = [float(row[metric]) for row in rows if row.get("valid") and row.get(metric) is not None]
    return statistics.median(samples) if samples else None


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    daemon_cpu = []
    daemon_rss = []
    for row in rows:
        daemon = row.get("daemon") or {}
        if daemon.get("cpu_percent_one_core") is not None:
            daemon_cpu.append(float(daemon["cpu_percent_one_core"]))
        if daemon.get("rss_mib_peak") is not None:
            daemon_rss.append(float(daemon["rss_mib_peak"]))
    return {
        "valid_repetitions": sum(1 for row in rows if row.get("valid")),
        "throughput_mib_s_median": median(rows, "throughput_mib_s"),
        "read_mib_s_median": median(rows, "read_mib_s"),
        "write_mib_s_median": median(rows, "write_mib_s"),
        "latency_p99_us_median": median(rows, "latency_p99_us"),
        "read_p99_us_median": median(rows, "read_p99_us"),
        "write_p99_us_median": median(rows, "write_p99_us"),
        "daemon_cpu_pct_one_core_median": statistics.median(daemon_cpu) if daemon_cpu else None,
        "daemon_rss_mib_peak_median": statistics.median(daemon_rss) if daemon_rss else None,
    }


def run_mount_case(case: MountCase, args: argparse.Namespace, work_root: Path) -> dict[str, Any]:
    case_root = work_root / case.name
    storage = case_root / "storage"
    mount = case_root / "mnt"
    out_dir = args.out / "cases" / case.name
    storage.mkdir(parents=True, exist_ok=True)
    mount.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    extra_env = {
        "PQC_ENABLE_QOS_THROTTLE_ON_WRITE": "1" if case.throttle else "0",
        "PQC_KEY_ROTATION_INTERVAL_S": "0",
    }
    if case.telemetry:
        telemetry = out_dir / "runtime_telemetry.txt"
        write_telemetry(telemetry, case.pressure)
        extra_env.update({
            "PQC_TELEMETRY_FILE": str(telemetry),
            "PQC_TELEMETRY_POLL_MS": str(case.poll_ms),
            "PQC_QOS_MEM_ENTER_UTIL": "0.70",
            "PQC_QOS_MEM_EXIT_UTIL": "0.60",
            "PQC_QOS_HOLD_SAMPLES": "2",
            "PQC_QOS_THROTTLE_SLEEP_US": "5000",
        })

    rows: list[dict[str, Any]] = []
    prep: list[dict[str, Any]] = []
    handle = aegisq.start_fuse(storage, mount, out_dir, args.password, extra_env)
    try:
        target = mount / "resource" / "mixed.dat"
        prep.append(seed_file(target, args.file_size_mib))
        for rep in range(args.repetitions):
            rows.append(run_simple_fio(
                fio_70_30(target, args.runtime_s, args.ramp_s),
                out_dir / "fio_raw" / f"mixed_70_30_rep_{rep:02d}.json",
                handle.proc.pid,
                args.fio_timeout_s,
                {"matrix": "mixed_70_30", "case": case.name, "repetition": rep},
            ))
    finally:
        cleanup = aegisq.stop_fuse(handle, mount, out_dir)
    sched = parse_latest_scheduler(out_dir)
    footprint = storage_footprint(storage)
    return {
        "case": case.name,
        "description": case.description,
        "telemetry": case.telemetry,
        "throttle": case.throttle,
        "pressure": case.pressure,
        "poll_ms": case.poll_ms,
        "preparation": prep,
        "rows": rows,
        "summary": summarize_rows(rows),
        "storage_footprint": footprint,
        "scheduler_stats": sched,
        "cleanup": cleanup,
    }


def run_read_recovery_cases(args: argparse.Namespace, work_root: Path) -> dict[str, Any]:
    name = "read_recovery_contention"
    case_root = work_root / name
    storage = case_root / "storage"
    mount = case_root / "mnt"
    out_dir = args.out / "cases" / name
    storage.mkdir(parents=True, exist_ok=True)
    mount.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    prep: list[dict[str, Any]] = []
    first = aegisq.start_fuse(storage, mount, out_dir / "seed_mount", args.password, {
        "PQC_KEY_ROTATION_INTERVAL_S": "0",
    })
    try:
        read_file = mount / "resource" / "read.dat"
        writer_dir = mount / "resource" / "writers"
        writer_dir.mkdir(parents=True, exist_ok=True)
        prep.append(seed_file(read_file, args.file_size_mib))
        prep.append(seed_file(writer_dir / "writer.dat", args.writer_file_size_mib))
    finally:
        seed_cleanup = aegisq.stop_fuse(first, mount, out_dir / "seed_mount")

    # Remount before measurements so the reads execute after recovery/remount
    # validation has reconstructed and authenticated committed state.
    second = aegisq.start_fuse(storage, mount, out_dir / "measure_mount", args.password, {
        "PQC_KEY_ROTATION_INTERVAL_S": "0",
    })
    rows_read: list[dict[str, Any]] = []
    rows_contended: list[dict[str, Any]] = []
    try:
        read_file = mount / "resource" / "read.dat"
        writer_dir = mount / "resource" / "writers"
        for rep in range(args.repetitions):
            rows_read.append(run_simple_fio(
                fio_readonly(read_file, args.runtime_s, args.ramp_s),
                out_dir / "fio_raw" / f"read_only_after_remount_rep_{rep:02d}.json",
                second.proc.pid,
                args.fio_timeout_s,
                {"matrix": "read_only_after_remount", "case": name, "repetition": rep},
            ))
        for rep in range(args.repetitions):
            rows_contended.append(run_concurrent_reader_writer(
                read_file,
                writer_dir,
                out_dir / "fio_raw" / f"read_with_writer_after_remount_rep_{rep:02d}.json",
                second.proc.pid,
                args.runtime_s,
                args.ramp_s,
                args.fio_timeout_s,
            ))
    finally:
        measure_cleanup = aegisq.stop_fuse(second, mount, out_dir / "measure_mount")

    return {
        "case": name,
        "description": "4 KiB random reads after remount validation, with and without a concurrent fdatasync writer",
        "preparation": prep,
        "seed_cleanup": seed_cleanup,
        "measure_cleanup": measure_cleanup,
        "read_only_rows": rows_read,
        "read_with_writer_rows": rows_contended,
        "read_only_summary": summarize_rows(rows_read),
        "read_with_writer_summary": summarize_rows(rows_contended),
        "storage_footprint": storage_footprint(storage),
        "scheduler_stats": parse_latest_scheduler(out_dir / "measure_mount"),
        "recovery_checks_enabled": "unmount/remount before measurement; reads authenticate committed records",
    }


def overhead(base: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    b = base["summary"]
    o = other["summary"]
    bt = b.get("throughput_mib_s_median") or 0.0
    ot = o.get("throughput_mib_s_median") or 0.0
    bp = b.get("latency_p99_us_median") or 0.0
    op = o.get("latency_p99_us_median") or 0.0
    return {
        "throughput_delta_mib_s": ot - bt,
        "throughput_delta_pct": None if bt == 0 else 100.0 * (ot - bt) / bt,
        "p99_delta_us": op - bp,
        "p99_delta_pct": None if bp == 0 else 100.0 * (op - bp) / bp,
    }


def markdown(payload: dict[str, Any]) -> str:
    cases = {case["case"]: case for case in payload["mixed_cases"]}
    read = payload["read_recovery_contention"]
    lines = [
        "# Resource/Contention Closeout",
        "",
        f"- Overall pass: `{str(payload['overall_pass']).lower()}`",
        f"- Repetitions: `{payload['repetitions']}`",
        f"- Runtime per row: `{payload['runtime_s']}` s plus `{payload['ramp_s']}` s ramp",
        "",
        "## Mixed 70/30 and Overheads",
        "",
        "| Case | Throughput MiB/s | p99 us | Daemon CPU % core | Daemon RSS MiB |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ["baseline_70_30", "telemetry_poll_20ms", "throttle_low_pressure"]:
        row = cases[name]["summary"]
        lines.append(
            f"| {name} | {num(row.get('throughput_mib_s_median'))} | "
            f"{num(row.get('latency_p99_us_median'))} | "
            f"{num(row.get('daemon_cpu_pct_one_core_median'))} | "
            f"{num(row.get('daemon_rss_mib_peak_median'))} |"
        )
    lines.extend([
        "",
        "## Footprint",
        "",
        "| Case | Data sidecar MiB | Journal sidecar MiB | xattr KiB | Managed data-plane bytes | GPU bytes |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in ["baseline_70_30", "telemetry_poll_20ms", "throttle_low_pressure"]:
        fp = cases[name]["storage_footprint"]["bytes_by_class"]
        sched = cases[name].get("scheduler_stats") or {}
        lines.append(
            f"| {name} | {mib(fp.get('data_sidecar'))} | {mib(fp.get('journal_sidecar'))} | "
            f"{kib(fp.get('xattr_bytes'))} | 0 | {int(sched.get('bytes_gpu') or 0)} |"
        )
    lines.extend([
        "",
        "## Read After Remount",
        "",
        "| Row | Read MiB/s | Read p99 us | Writer MiB/s | Daemon CPU % core | Daemon RSS MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, row in [
        ("read_only_after_remount", read["read_only_summary"]),
        ("read_with_writer_after_remount", read["read_with_writer_summary"]),
    ]:
        lines.append(
            f"| {label} | {num(row.get('read_mib_s_median'))} | "
            f"{num(row.get('read_p99_us_median'))} | {num(row.get('write_mib_s_median'))} | "
            f"{num(row.get('daemon_cpu_pct_one_core_median'))} | "
            f"{num(row.get('daemon_rss_mib_peak_median'))} |"
        )
    lines.extend([
        "",
        "## Interpretation Guard",
        "",
        "- Managed data-plane bytes are reported as zero for these mounted rows because the foreground AES-GCM data plane is configured CPU-first; rows with shutdown scheduler summaries report zero GPU bytes.",
        "- The read rows are post-remount/authenticated-read rows, not a physical power-loss certification.",
    ])
    return "\n".join(lines) + "\n"


def num(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2f}"


def mib(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) / (1024 * 1024):.2f}"


def kib(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) / 1024:.2f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--password", default=os.environ.get("PQC_MASTER_PASSWORD", "aegisq-validation-password"))
    parser.add_argument("--file-size-mib", type=int, default=64)
    parser.add_argument("--writer-file-size-mib", type=int, default=16)
    parser.add_argument("--runtime-s", type=float, default=4.0)
    parser.add_argument("--ramp-s", type=float, default=1.0)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--fio-timeout-s", type=float, default=90.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.out = args.out if args.out.is_absolute() else ROOT / args.out
    if args.out.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.out} exists; pass --overwrite")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    if shutil.which("fio") is None:
        raise SystemExit("fio is required")

    work_root = Path(tempfile.mkdtemp(prefix="aegisq_resource_contention_"))
    try:
        mixed_cases = [run_mount_case(case, args, work_root) for case in CASES]
        read_case = run_read_recovery_cases(args, work_root)
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    by_case = {case["case"]: case for case in mixed_cases}
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": "code/experiments/run_resource_contention_closeout.py",
        "scope": (
            "Targeted resource, telemetry-overhead, and post-remount read "
            "contention rows for the mounted AEGIS-Q path."
        ),
        "runtime_s": args.runtime_s,
        "ramp_s": args.ramp_s,
        "repetitions": args.repetitions,
        "mixed_cases": mixed_cases,
        "overheads_vs_baseline": {
            "telemetry_poll_20ms": overhead(by_case["baseline_70_30"], by_case["telemetry_poll_20ms"]),
            "throttle_low_pressure": overhead(by_case["baseline_70_30"], by_case["throttle_low_pressure"]),
        },
        "read_recovery_contention": read_case,
    }
    valid_rows = []
    for case in mixed_cases:
        valid_rows.extend(row.get("valid") for row in case["rows"])
    valid_rows.extend(row.get("valid") for row in read_case["read_only_rows"])
    valid_rows.extend(row.get("valid") for row in read_case["read_with_writer_rows"])
    payload["overall_pass"] = all(valid_rows)

    json_path = args.out / "resource_contention_closeout.json"
    md_path = args.out / "resource_contention_closeout.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(markdown(payload), encoding="utf-8")
    print(json.dumps({
        "overall_pass": payload["overall_pass"],
        "json": relpath(json_path),
        "markdown": relpath(md_path),
    }, indent=2, sort_keys=True))
    return 0 if payload["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
