#!/usr/bin/env python3
"""Run the Jetson data-intensive workload suite across filesystem modes."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import run_edge_data_intensive_suite as edge
import run_frozen_dmcrypt_contract as dmcrypt
import run_frozen_gocryptfs_contract as gocryptfs


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "artifacts" / "validation" / "edge_baseline_matrix"


@dataclass
class MountedMode:
    mode: str
    mount_dir: Path
    cleanup: Callable[[], dict[str, Any]]
    metadata: dict[str, Any]


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def relpath(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def command_available(name: str) -> bool:
    return shutil.which(name) is not None


def mount_plaintext(mode_dir: Path, _out_dir: Path, _password: str, _image_size_mib: int) -> MountedMode:
    root = mode_dir / "plaintext_root"
    root.mkdir(parents=True, exist_ok=True)

    def cleanup() -> dict[str, Any]:
        return {"removed": False, "note": "plaintext temporary directory retained until parent cleanup"}

    return MountedMode("plaintext", root, cleanup, {"filesystem_mode": "plaintext_lowerfs"})


def mount_aegisq(mode_dir: Path, out_dir: Path, password: str, _image_size_mib: int) -> MountedMode:
    storage = mode_dir / "aegisq_storage"
    mount = mode_dir / "aegisq_mnt"
    storage.mkdir(parents=True, exist_ok=True)
    mount.mkdir(parents=True, exist_ok=True)
    handle = edge.start_fuse(storage, mount, out_dir / "aegisq", password)

    def cleanup() -> dict[str, Any]:
        return edge.stop_fuse(handle, mount)

    return MountedMode("aegisq", mount, cleanup, {
        "filesystem_mode": "aegisq_full_djc",
        "fuse_bin": relpath(edge.FUSE_BIN),
    })


def mount_gocryptfs(mode_dir: Path, out_dir: Path, password: str, _image_size_mib: int) -> MountedMode:
    if not command_available("gocryptfs"):
        raise RuntimeError("gocryptfs binary is unavailable")
    cipher = mode_dir / "gocryptfs_cipher"
    mount = mode_dir / "gocryptfs_mnt"
    secret = mode_dir / "gocryptfs_secret"
    cipher.mkdir(parents=True, exist_ok=True)
    mount.mkdir(parents=True, exist_ok=True)
    secret.mkdir(parents=True, exist_ok=True)
    passfile = secret / "passfile"
    gocryptfs.write_passfile(passfile, password)
    init = gocryptfs.init_cipher_dir(cipher, passfile, out_dir / "gocryptfs")
    if init.get("returncode") != 0:
        raise RuntimeError("gocryptfs init failed")
    handle = gocryptfs.start_gocryptfs(cipher, mount, passfile, out_dir / "gocryptfs")

    def cleanup() -> dict[str, Any]:
        return gocryptfs.stop_gocryptfs(handle, mount, out_dir / "gocryptfs")

    return MountedMode("gocryptfs", mount, cleanup, {
        "filesystem_mode": "gocryptfs",
        "init": init,
    })


def mount_dmcrypt(mode_dir: Path, out_dir: Path, password: str, image_size_mib: int) -> MountedMode:
    if not command_available("cryptsetup"):
        raise RuntimeError("cryptsetup binary is unavailable")
    handle = dmcrypt.setup_dmcrypt(out_dir / "dmcrypt", image_size_mib, password)

    def cleanup() -> dict[str, Any]:
        return dmcrypt.teardown_dmcrypt(handle, out_dir / "dmcrypt", password, remove_work_dir=True)

    return MountedMode("dmcrypt", handle.mount_dir, cleanup, {
        "filesystem_mode": "dm_crypt_ext4",
        "image_size_mib": image_size_mib,
        "setup_steps": handle.setup_steps,
    })


MOUNTERS: dict[str, Callable[[Path, Path, str, int], MountedMode]] = {
    "plaintext": mount_plaintext,
    "gocryptfs": mount_gocryptfs,
    "dmcrypt": mount_dmcrypt,
    "aegisq": mount_aegisq,
}


def run_workloads(mount_dir: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    opencv_frames = args.opencv_frames if args.opencv_frames is not None else args.frames
    selected = set(args.workloads)
    workloads: list[dict[str, Any]] = []
    if "gstreamer" in selected:
        workloads.append(edge.gstreamer_frame_ingest(mount_dir, args.frames, args.width, args.height))
    if "ffmpeg" in selected:
        workloads.append(edge.ffmpeg_svt_av1_encode(mount_dir, args.encode_frames, args.width, args.height))
    if "opencv" in selected:
        workloads.append(edge.opencv_frame_archive(mount_dir, opencv_frames, args.width, args.height))
    if "mcap" in selected:
        workloads.append(edge.mcap_sensor_bag(mount_dir, args.sensor_segments, args.sensor_samples, args.sensor_channels))
    if "vector" in selected:
        workloads.append(edge.vector_spill_workload(mount_dir, args.vector_batches, args.vectors_per_batch, args.vector_dims))
    return workloads


def latency_ms(row: dict[str, Any]) -> float:
    latency = row.get("write_fsync_latency")
    if isinstance(latency, dict) and latency.get("p99_ms") is not None:
        return float(latency["p99_ms"])
    return float(row.get("wall_ms", 0.0))


def summarize_mode(mode: str, workloads: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "mode": mode,
        "pass": all(row.get("pass") is True for row in workloads),
        "workloads": {
            row["workload"]: {
                "throughput_mib_s": float(row.get("throughput_mib_s", 0.0)),
                "latency_p99_or_wall_ms": latency_ms(row),
                "files": int(row.get("summary", {}).get("files", 0)),
                "total_mib": float(row.get("summary", {}).get("total_mib", 0.0)),
                "pass": row.get("pass") is True,
            }
            for row in workloads
        },
    }


def run_mode(mode: str, args: argparse.Namespace, work_root: Path) -> dict[str, Any]:
    mode_dir = work_root / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir / "modes" / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    mounted: MountedMode | None = None
    cleanup: dict[str, Any] = {}
    start = time.monotonic_ns()
    try:
        mounted = MOUNTERS[mode](mode_dir, args.out_dir, args.password, args.dmcrypt_image_size_mib)
        workloads = run_workloads(mounted.mount_dir, args)
        cleanup = mounted.cleanup()
        mounted = None
        result = {
            "mode": mode,
            "metadata": result_safe_metadata(mode, workloads),
            "mount_metadata": {},
            "workloads": workloads,
            "summary": summarize_mode(mode, workloads),
            "cleanup": cleanup,
            "wall_ms": (time.monotonic_ns() - start) / 1_000_000.0,
            "pass": all(row.get("pass") is True for row in workloads),
        }
    except Exception as exc:
        result = {
            "mode": mode,
            "error": repr(exc),
            "workloads": [],
            "summary": {"mode": mode, "pass": False, "workloads": {}},
            "cleanup": cleanup,
            "wall_ms": (time.monotonic_ns() - start) / 1_000_000.0,
            "pass": False,
        }
    finally:
        if mounted is not None:
            try:
                cleanup = mounted.cleanup()
            except Exception as exc:  # pragma: no cover - cleanup best effort
                cleanup = {"error": repr(exc)}
    (out_dir / f"{mode}_edge_workloads.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def result_safe_metadata(mode: str, workloads: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "mode": mode,
        "workload_count": len(workloads),
        "retains_secret_material": False,
    }


def build_matrix(results: list[dict[str, Any]]) -> dict[str, Any]:
    modes = [row["mode"] for row in results]
    workload_ids: list[str] = []
    for result in results:
        for workload in result.get("workloads", []):
            if workload["workload"] not in workload_ids:
                workload_ids.append(workload["workload"])
    matrix: dict[str, Any] = {}
    for wid in workload_ids:
        matrix[wid] = {}
        for result in results:
            mode = result["mode"]
            found = next((row for row in result.get("workloads", []) if row.get("workload") == wid), None)
            if found is None:
                continue
            matrix[wid][mode] = {
                "throughput_mib_s": float(found.get("throughput_mib_s", 0.0)),
                "latency_p99_or_wall_ms": latency_ms(found),
                "total_mib": float(found.get("summary", {}).get("total_mib", 0.0)),
                "files": int(found.get("summary", {}).get("files", 0)),
                "pass": found.get("pass") is True,
            }
    return {"modes": modes, "workloads": workload_ids, "matrix": matrix}


def write_markdown(report: dict[str, Any], path: Path) -> None:
    matrix = report["comparison"]["matrix"]
    modes = report["comparison"]["modes"]
    lines = [
        "# Edge Baseline Matrix",
        "",
        f"- Overall pass: `{str(report['overall_pass']).lower()}`",
        f"- Modes: `{', '.join(modes)}`",
        "",
        "## Throughput (MiB/s)",
        "",
        "| Workload | " + " | ".join(modes) + " |",
        "| --- | " + " | ".join("---:" for _ in modes) + " |",
    ]
    for wid, row in matrix.items():
        vals = [row.get(mode, {}).get("throughput_mib_s", 0.0) for mode in modes]
        lines.append("| `" + wid + "` | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    lines.extend([
        "",
        "## Latency (p99 fsync if available, otherwise workload wall time; ms)",
        "",
        "| Workload | " + " | ".join(modes) + " |",
        "| --- | " + " | ".join("---:" for _ in modes) + " |",
    ])
    for wid, row in matrix.items():
        vals = [row.get(mode, {}).get("latency_p99_or_wall_ms", 0.0) for mode in modes]
        lines.append("| `" + wid + "` | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--modes", nargs="+", default=["plaintext", "gocryptfs", "dmcrypt", "aegisq"],
                        choices=sorted(MOUNTERS))
    parser.add_argument("--workloads", nargs="+",
                        default=["gstreamer", "ffmpeg", "opencv", "mcap", "vector"],
                        choices=["gstreamer", "ffmpeg", "opencv", "mcap", "vector"])
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--opencv-frames", type=int, default=None)
    parser.add_argument("--encode-frames", type=int, default=90)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--sensor-segments", type=int, default=24)
    parser.add_argument("--sensor-samples", type=int, default=4096)
    parser.add_argument("--sensor-channels", type=int, default=12)
    parser.add_argument("--vector-batches", type=int, default=24)
    parser.add_argument("--vectors-per-batch", type=int, default=1024)
    parser.add_argument("--vector-dims", type=int, default=256)
    parser.add_argument("--dmcrypt-image-size-mib", type=int, default=512)
    parser.add_argument("--password", default=os.environ.get("PQC_MASTER_PASSWORD", "aegisq-validation-password"))
    parser.add_argument("--keep-work-dir", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    work_root = Path(tempfile.mkdtemp(prefix="aegisq-edge-baseline-matrix-", dir="/tmp"))
    try:
        results = [run_mode(mode, args, work_root) for mode in args.modes]
        report = {
            "schema": "aegisq.edge_baseline_matrix.v1",
            "created_utc": now_utc(),
            "scope": [
                "Same Jetson data-intensive workload suite across plaintext, gocryptfs, dm-crypt/ext4, and AEGIS-Q.",
                "Throughput is MiB/s over workload wall time; latency is p99 file fsync where the workload has per-file fsync samples, otherwise workload wall time.",
                "This is a mounted workload comparison, not full POSIX certification or DeepStream/Autoware compliance.",
            ],
            "results": results,
            "comparison": build_matrix(results),
            "overall_pass": all(result.get("pass") is True for result in results),
        }
        json_path = args.out_dir / "edge_baseline_matrix.json"
        md_path = args.out_dir / "edge_baseline_matrix.md"
        json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        write_markdown(report, md_path)
        print(json.dumps({
            "overall_pass": report["overall_pass"],
            "json": relpath(json_path),
            "markdown": relpath(md_path),
            "modes": args.modes,
        }, indent=2, sort_keys=True))
        return 0 if report["overall_pass"] else 1
    finally:
        if args.keep_work_dir:
            print(json.dumps({"kept_work_dir": str(work_root)}, sort_keys=True))
        else:
            shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
