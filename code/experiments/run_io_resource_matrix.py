#!/usr/bin/env python3
"""Targeted read-ratio, writer-scaling, and daemon-resource matrix.

This harness is intentionally narrower than the frozen contract.  It answers
the review question about read-heavy ratios, multi-client writer scaling, RSS,
and CPU utilization without changing the frozen D/J/C baseline row.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import run_frozen_aegisq_contract as aegisq
import run_frozen_gocryptfs_contract as gocryptfs


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "artifacts" / "validation" / "io_resource_matrix"


@dataclass
class ModeHandle:
    mode: str
    mount_dir: Path
    daemon_pid: int | None
    cleanup: Any


def relpath(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_status_kib(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def read_proc_cpu_seconds(pid: int) -> float | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()
        ticks = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
        return (int(fields[13]) + int(fields[14])) / float(ticks)
    except (OSError, IndexError, KeyError, ValueError):
        return None


def sample_daemon(pid: int | None, start_cpu: float | None, start_t: float) -> dict[str, Any]:
    if pid is None:
        return {"available": False}
    rss = read_status_kib(pid)
    cpu = read_proc_cpu_seconds(pid)
    now = time.monotonic()
    cpu_percent = None
    if start_cpu is not None and cpu is not None and now > start_t:
        cpu_percent = 100.0 * (cpu - start_cpu) / (now - start_t)
    return {
        "available": True,
        "pid": pid,
        "rss_mib": None if rss is None else rss / 1024.0,
        "cpu_seconds": cpu,
        "cpu_percent_one_core": cpu_percent,
    }


def command_capture(argv: list[str], timeout_s: float = 10.0) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            argv,
            cwd=ROOT,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
        )
        return {
            "argv": argv,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "argv": argv,
            "returncode": None,
            "timeout": True,
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
        }


def mount_plaintext(mode_dir: Path, _out_dir: Path, _password: str) -> ModeHandle:
    mount = mode_dir / "plaintext_root"
    mount.mkdir(parents=True, exist_ok=True)
    return ModeHandle("plaintext", mount, None, lambda: {"mode": "plaintext", "unmounted": True})


def mount_gocryptfs(mode_dir: Path, out_dir: Path, password: str) -> ModeHandle:
    cipher = mode_dir / "gocryptfs_cipher"
    mount = mode_dir / "gocryptfs_mnt"
    secret = mode_dir / "secret"
    cipher.mkdir(parents=True, exist_ok=True)
    mount.mkdir(parents=True, exist_ok=True)
    secret.mkdir(parents=True, exist_ok=True)
    passfile = secret / "passfile"
    gocryptfs.write_passfile(passfile, password)
    init = gocryptfs.init_cipher_dir(cipher, passfile, out_dir / "gocryptfs")
    if init.get("returncode") != 0:
        raise RuntimeError("gocryptfs init failed")
    handle = gocryptfs.start_gocryptfs(cipher, mount, passfile, out_dir / "gocryptfs")
    return ModeHandle(
        "gocryptfs",
        mount,
        handle.proc.pid,
        lambda: gocryptfs.stop_gocryptfs(handle, mount, out_dir / "gocryptfs"),
    )


def mount_aegisq(mode_dir: Path, out_dir: Path, password: str) -> ModeHandle:
    storage = mode_dir / "aegisq_storage"
    mount = mode_dir / "aegisq_mnt"
    storage.mkdir(parents=True, exist_ok=True)
    mount.mkdir(parents=True, exist_ok=True)
    handle = aegisq.start_fuse(storage, mount, out_dir / "aegisq", password)
    return ModeHandle(
        "aegisq",
        mount,
        handle.proc.pid,
        lambda: aegisq.stop_fuse(handle, mount, out_dir / "aegisq"),
    )


MOUNTERS = {
    "plaintext": mount_plaintext,
    "gocryptfs": mount_gocryptfs,
    "aegisq": mount_aegisq,
}


def write_seed_file(path: Path, size_mib: int) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    block = (b"AEGISQ-IO-MATRIX-" * 65536)[:1024 * 1024]
    start = time.monotonic()
    with path.open("wb", buffering=0) as fp:
        for _ in range(size_mib):
            fp.write(block)
        os.fsync(fp.fileno())
    return {
        "path": relpath(path),
        "size_mib": size_mib,
        "wall_s": time.monotonic() - start,
    }


def run_fio_sampled(
    argv: list[str],
    out_path: Path,
    daemon_pid: int | None,
    timeout_s: float,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    command_path = out_path.with_suffix(".command.json")
    stderr_path = out_path.with_suffix(".stderr.txt")
    start_cpu = read_proc_cpu_seconds(daemon_pid) if daemon_pid is not None else None
    start_t = time.monotonic()
    rss_samples: list[float] = []
    proc = subprocess.Popen(
        argv,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    timed_out = False
    stdout_parts: list[str] = []
    stderr = ""
    try:
        while proc.poll() is None:
            if daemon_pid is not None:
                rss = read_status_kib(daemon_pid)
                if rss is not None:
                    rss_samples.append(rss / 1024.0)
            if time.monotonic() - start_t > timeout_s:
                timed_out = True
                proc.send_signal(signal.SIGTERM)
                time.sleep(0.2)
                if proc.poll() is None:
                    proc.kill()
                break
            time.sleep(0.1)
        stdout, stderr = proc.communicate(timeout=5)
        stdout_parts.append(stdout)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        stdout, stderr = proc.communicate()
        stdout_parts.append(stdout)
    end_t = time.monotonic()
    stdout_text = "".join(stdout_parts)
    out_path.write_text(stdout_text, encoding="utf-8")
    stderr_path.write_text(stderr, encoding="utf-8")
    daemon = sample_daemon(daemon_pid, start_cpu, start_t)
    if rss_samples:
        daemon["rss_mib_peak"] = max(rss_samples)
        daemon["rss_mib_median"] = statistics.median(rss_samples)
    command = {
        "argv": argv,
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "timeout_s": timeout_s,
        "stdout_json": relpath(out_path),
        "stderr": relpath(stderr_path),
        "wall_s": end_t - start_t,
        "daemon": daemon,
    }
    command_path.write_text(json.dumps(command, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return command


def parse_fio(command: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    result.update({
        "valid": False,
        "returncode": command.get("returncode"),
        "timed_out": command.get("timed_out"),
        "fio_json": command.get("stdout_json"),
        "fio_stderr": command.get("stderr"),
        "wall_s": command.get("wall_s"),
        "daemon": command.get("daemon"),
    })
    if command.get("returncode") != 0 or command.get("timed_out"):
        result["error"] = "fio failed or timed out"
        return result
    try:
        payload = json.loads((ROOT / command["stdout_json"]).read_text(encoding="utf-8"))
        job = payload["jobs"][0]
    except (OSError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        result["error"] = f"fio parse failed: {exc}"
        return result
    read = job.get("read", {})
    write = job.get("write", {})
    read_bytes = float(read.get("io_bytes", 0.0))
    write_bytes = float(write.get("io_bytes", 0.0))
    runtime_ms = max(float(read.get("runtime", 0.0)), float(write.get("runtime", 0.0)), 1.0)
    result.update({
        "read_mib_s": read_bytes / (1024 * 1024) / (runtime_ms / 1000.0),
        "write_mib_s": write_bytes / (1024 * 1024) / (runtime_ms / 1000.0),
        "throughput_mib_s": (read_bytes + write_bytes) / (1024 * 1024) / (runtime_ms / 1000.0),
        "read_iops": float(read.get("iops", 0.0)),
        "write_iops": float(write.get("iops", 0.0)),
        "read_p99_us": fio_pct_us(read, "99.000000"),
        "write_p99_us": fio_pct_us(write, "99.000000"),
        "fio_usr_cpu_pct": float(job.get("usr_cpu", 0.0)),
        "fio_sys_cpu_pct": float(job.get("sys_cpu", 0.0)),
        "valid": True,
    })
    p99_values = [v for v in (result["read_p99_us"], result["write_p99_us"]) if v is not None]
    result["latency_p99_us"] = max(p99_values) if p99_values else None
    return result


def fio_pct_us(section: dict[str, Any], pct: str) -> float | None:
    try:
        return float(section["clat_ns"]["percentile"][pct]) / 1000.0
    except (KeyError, TypeError, ValueError):
        return None


def median_metric(rows: list[dict[str, Any]], metric: str) -> float | None:
    samples = [float(row[metric]) for row in rows if row.get("valid") and row.get(metric) is not None]
    return statistics.median(samples) if samples else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"read_ratio": {}, "writer_scaling": {}, "resource": {}}
    for row in rows:
        if not row.get("valid"):
            continue
        mode = row["mode"]
        if row["matrix"] == "read_ratio":
            key = str(row["read_percent"])
            summary["read_ratio"].setdefault(key, {})[mode] = summarize_subset(
                [r for r in rows if r.get("matrix") == "read_ratio"
                 and r.get("read_percent") == row["read_percent"] and r.get("mode") == mode]
            )
            if row["read_percent"] == 70:
                summary["resource"][mode] = summarize_subset(
                    [r for r in rows if r.get("matrix") == "read_ratio"
                     and r.get("read_percent") == 70 and r.get("mode") == mode]
                )
        elif row["matrix"] == "writer_scaling":
            key = str(row["clients"])
            summary["writer_scaling"].setdefault(key, {})[mode] = summarize_subset(
                [r for r in rows if r.get("matrix") == "writer_scaling"
                 and r.get("clients") == row["clients"] and r.get("mode") == mode]
            )
    return summary


def summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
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
        "throughput_mib_s_median": median_metric(rows, "throughput_mib_s"),
        "latency_p99_us_median": median_metric(rows, "latency_p99_us"),
        "read_mib_s_median": median_metric(rows, "read_mib_s"),
        "write_mib_s_median": median_metric(rows, "write_mib_s"),
        "fio_cpu_pct_median": median_metric(
            [dict(row, fio_cpu_pct=(row.get("fio_usr_cpu_pct") or 0.0) + (row.get("fio_sys_cpu_pct") or 0.0))
             for row in rows],
            "fio_cpu_pct",
        ),
        "daemon_cpu_pct_one_core_median": statistics.median(daemon_cpu) if daemon_cpu else None,
        "daemon_rss_mib_peak_median": statistics.median(daemon_rss) if daemon_rss else None,
    }


def read_ratio_argv(path: Path, read_percent: int, runtime_s: float, ramp_s: float) -> list[str]:
    if read_percent >= 100:
        return [
            "fio", "--name=read_ratio", "--ioengine=psync", "--rw=randread",
            "--bs=4k", "--direct=0", "--iodepth=1", "--numjobs=1",
            f"--filename={path}", "--time_based", f"--runtime={runtime_s:g}",
            f"--ramp_time={ramp_s:g}", "--output-format=json",
        ]
    return [
        "fio", "--name=read_ratio", "--ioengine=psync", "--rw=randrw",
        f"--rwmixread={read_percent}", "--bs=4k", "--direct=0", "--fdatasync=1",
        "--iodepth=1", "--numjobs=1", f"--filename={path}", "--time_based",
        f"--runtime={runtime_s:g}", f"--ramp_time={ramp_s:g}", "--output-format=json",
    ]


def writer_argv(directory: Path, clients: int, runtime_s: float, ramp_s: float) -> list[str]:
    return [
        "fio", "--name=writer_scale", "--ioengine=psync", "--rw=randwrite",
        "--bs=4k", "--direct=0", "--fdatasync=1", "--iodepth=1",
        f"--numjobs={clients}", "--filename_format=$jobnum", "--allow_file_create=0",
        "--overwrite=1", f"--directory={directory}", "--time_based",
        f"--runtime={runtime_s:g}", f"--ramp_time={ramp_s:g}", "--group_reporting=1",
        "--output-format=json",
    ]


def run_mode(mode: str, args: argparse.Namespace, work_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    mode_root = work_root / mode
    mode_out = args.out / "modes" / mode
    mode_root.mkdir(parents=True, exist_ok=True)
    mode_out.mkdir(parents=True, exist_ok=True)
    handle = MOUNTERS[mode](mode_root, mode_out, args.password)
    rows: list[dict[str, Any]] = []
    prep: list[dict[str, Any]] = []
    try:
        ratio_file = handle.mount_dir / "io_matrix" / "ratio.dat"
        prep.append(write_seed_file(ratio_file, args.file_size_mib))
        writer_dir = handle.mount_dir / "io_matrix" / "writers"
        writer_dir.mkdir(parents=True, exist_ok=True)
        for index in range(max(args.writer_clients)):
            prep.append(write_seed_file(writer_dir / str(index), args.writer_file_size_mib))

        for read_percent in args.read_ratios:
            for rep in range(args.repetitions):
                label = f"read_ratio_{read_percent}_rep_{rep:02d}"
                command = run_fio_sampled(
                    read_ratio_argv(ratio_file, read_percent, args.runtime_s, args.ramp_s),
                    mode_out / "fio_raw" / f"{label}.json",
                    handle.daemon_pid,
                    args.fio_timeout_s,
                )
                rows.append(parse_fio(command, {
                    "mode": mode,
                    "matrix": "read_ratio",
                    "read_percent": read_percent,
                    "repetition": rep,
                }))
        for clients in args.writer_clients:
            for rep in range(args.repetitions):
                label = f"writer_clients_{clients}_rep_{rep:02d}"
                command = run_fio_sampled(
                    writer_argv(writer_dir, clients, args.runtime_s, args.ramp_s),
                    mode_out / "fio_raw" / f"{label}.json",
                    handle.daemon_pid,
                    args.fio_timeout_s,
                )
                rows.append(parse_fio(command, {
                    "mode": mode,
                    "matrix": "writer_scaling",
                    "clients": clients,
                    "repetition": rep,
                }))
    finally:
        cleanup = handle.cleanup()
    return rows, {"mode": mode, "preparation": prep, "cleanup": cleanup}


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "mode", "matrix", "read_percent", "clients", "repetition", "valid",
        "throughput_mib_s", "read_mib_s", "write_mib_s", "latency_p99_us",
        "read_p99_us", "write_p99_us", "fio_usr_cpu_pct", "fio_sys_cpu_pct",
        "fio_json", "fio_stderr",
    ]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# I/O Resource Matrix",
        "",
        f"- Overall pass: `{str(payload['overall_pass']).lower()}`",
        f"- Modes: `{', '.join(payload['modes'])}`",
        f"- Read ratios: `{payload['read_ratios']}`",
        f"- Writer clients: `{payload['writer_clients']}`",
        "",
        "## Read-Ratio Throughput (MiB/s)",
        "",
        "| Read % | Plaintext | gocryptfs | AEGIS-Q |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for ratio, modes in payload["summary"]["read_ratio"].items():
        lines.append(
            f"| {ratio} | {fmt(modes, 'plaintext')} | {fmt(modes, 'gocryptfs')} | {fmt(modes, 'aegisq')} |"
        )
    lines.extend([
        "",
        "## Writer Scaling Throughput (MiB/s)",
        "",
        "| Clients | Plaintext | gocryptfs | AEGIS-Q |",
        "| ---: | ---: | ---: | ---: |",
    ])
    for clients, modes in payload["summary"]["writer_scaling"].items():
        lines.append(
            f"| {clients} | {fmt(modes, 'plaintext')} | {fmt(modes, 'gocryptfs')} | {fmt(modes, 'aegisq')} |"
        )
    lines.extend([
        "",
        "## Resource Summary at 70/30",
        "",
        "| Mode | Daemon CPU % of one core | Daemon RSS peak MiB | fio CPU % |",
        "| --- | ---: | ---: | ---: |",
    ])
    for mode, row in payload["summary"]["resource"].items():
        lines.append(
            f"| {mode} | {num(row.get('daemon_cpu_pct_one_core_median'))} | "
            f"{num(row.get('daemon_rss_mib_peak_median'))} | {num(row.get('fio_cpu_pct_median'))} |"
        )
    return "\n".join(lines) + "\n"


def fmt(modes: dict[str, Any], mode: str) -> str:
    row = modes.get(mode)
    if not row:
        return "n/a"
    return num(row.get("throughput_mib_s_median"))


def num(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--password", default=os.environ.get("PQC_MASTER_PASSWORD", "aegisq-validation-password"))
    parser.add_argument("--modes", default="plaintext,gocryptfs,aegisq")
    parser.add_argument("--read-ratios", default="50,70,90,100")
    parser.add_argument("--writer-clients", default="1,2,4")
    parser.add_argument("--file-size-mib", type=int, default=64)
    parser.add_argument("--writer-file-size-mib", type=int, default=16)
    parser.add_argument("--runtime-s", type=float, default=4.0)
    parser.add_argument("--ramp-s", type=float, default=1.0)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--fio-timeout-s", type=float, default=90.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    args.out = args.out if args.out.is_absolute() else ROOT / args.out
    args.read_ratios = [int(item) for item in str(args.read_ratios).split(",") if item]
    args.writer_clients = [int(item) for item in str(args.writer_clients).split(",") if item]
    modes = [item.strip() for item in str(args.modes).split(",") if item.strip()]
    if args.out.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.out} exists; pass --overwrite")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    if shutil.which("fio") is None:
        raise SystemExit("fio is required")
    for mode in modes:
        if mode not in MOUNTERS:
            raise SystemExit(f"unsupported mode: {mode}")
        if mode == "gocryptfs" and shutil.which("gocryptfs") is None:
            raise SystemExit("gocryptfs is required")

    work_root = Path(tempfile.mkdtemp(prefix="aegisq_io_matrix_"))
    rows: list[dict[str, Any]] = []
    mode_meta: list[dict[str, Any]] = []
    try:
        for mode in modes:
            mode_rows, meta = run_mode(mode, args, work_root)
            rows.extend(mode_rows)
            mode_meta.append(meta)
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": "code/experiments/run_io_resource_matrix.py",
        "scope": (
            "Targeted read-heavy/mixed I/O, multi-client writer, and daemon "
            "RSS/CPU utilization evidence; not a replacement for the frozen D/J/C baseline."
        ),
        "modes": modes,
        "read_ratios": args.read_ratios,
        "writer_clients": args.writer_clients,
        "runtime_s": args.runtime_s,
        "ramp_s": args.ramp_s,
        "repetitions": args.repetitions,
        "rows": rows,
        "mode_metadata": mode_meta,
        "summary": summarize(rows),
    }
    payload["overall_pass"] = all(row.get("valid") for row in rows)
    json_path = args.out / "io_resource_matrix.json"
    csv_path = args.out / "io_resource_matrix.csv"
    md_path = args.out / "io_resource_matrix.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(rows, csv_path)
    md_path.write_text(markdown(payload), encoding="utf-8")
    print(json.dumps({
        "overall_pass": payload["overall_pass"],
        "rows": len(rows),
        "json": relpath(json_path),
        "csv": relpath(csv_path),
        "markdown": relpath(md_path),
    }, indent=2, sort_keys=True))
    return 0 if payload["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
