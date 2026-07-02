#!/usr/bin/env python3
"""Run a mounted Jetson-style data-intensive edge workload suite.

The suite is intentionally storage-facing.  It does not install heavyweight
frameworks such as DeepStream or Autoware.  Instead it exercises installed
Jetson/JetPack-adjacent components and common edge data paths on the mounted
AEGIS-Q runtime: GStreamer frame ingest, OpenCV image batches, sensor segment
logs, and feature-vector spill files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from mcap.writer import Writer


ROOT = Path(__file__).resolve().parents[2]
FUSE_BIN = Path(os.environ.get("PQC_FUSE_BIN", ROOT / "build" / "pqc_fuse"))
DEFAULT_OUT = ROOT / "artifacts" / "validation" / "edge_data_intensive_suite"


@dataclass
class FuseHandle:
    proc: subprocess.Popen[bytes]
    stdout: Any
    stderr: Any


def relpath(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * q)
    return ordered[index]


def summarize_ms(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(values),
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "p99_ms": percentile(values, 0.99),
        "max_ms": max(values),
    }


def mount_is_visible(mount_dir: Path) -> bool:
    return subprocess.run(
        ["mountpoint", "-q", str(mount_dir)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def fusermount_command() -> str:
    for name in ("fusermount3", "fusermount"):
        if shutil.which(name):
            return name
    return "fusermount3"


def start_fuse(storage_dir: Path, mount_dir: Path, out_dir: Path, password: str) -> FuseHandle:
    log_dir = out_dir / "daemon_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout = (log_dir / "pqc_fuse.stdout.txt").open("wb")
    stderr = (log_dir / "pqc_fuse.stderr.txt").open("wb")
    env = os.environ.copy()
    env.update({
        "PQC_MASTER_PASSWORD": password,
        "PQC_FRESHNESS_ANCHOR_BACKEND": "file",
        "PQC_FRESHNESS_ANCHOR_PATH": str(storage_dir / ".anchor"),
        "PQC_ENABLE_QOS_THROTTLE_ON_WRITE": "0",
        "PQC_KEY_ROTATION_INTERVAL_S": "0",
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
        if mount_is_visible(mount_dir):
            return FuseHandle(proc=proc, stdout=stdout, stderr=stderr)
        if proc.poll() is not None:
            stdout.close()
            stderr.close()
            raise RuntimeError(f"FUSE exited before mount: rc={proc.returncode}")
        time.sleep(0.05)
    stdout.close()
    stderr.close()
    raise TimeoutError("timed out waiting for AEGIS-Q FUSE mount")


def stop_fuse(handle: FuseHandle | None, mount_dir: Path) -> dict[str, Any]:
    unmount_rc: int | None = None
    unmount_stderr = ""
    if mount_is_visible(mount_dir):
        unmount = subprocess.run(
            [fusermount_command(), "-u", str(mount_dir)],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        unmount_rc = unmount.returncode
        unmount_stderr = unmount.stderr.strip()
        if unmount_rc != 0:
            lazy = subprocess.run(
                [fusermount_command(), "-uz", str(mount_dir)],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            unmount_rc = lazy.returncode
            unmount_stderr = lazy.stderr.strip()
    fuse_rc: int | None = None
    if handle is not None:
        if handle.proc.poll() is None:
            handle.proc.send_signal(signal.SIGINT)
            try:
                handle.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                handle.proc.kill()
                handle.proc.wait(timeout=5)
        fuse_rc = handle.proc.returncode
        handle.stdout.close()
        handle.stderr.close()
    return {"unmount_rc": unmount_rc, "unmount_stderr": unmount_stderr, "fuse_rc": fuse_rc}


def fsync_directory(path: Path) -> float:
    start = time.monotonic_ns()
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return (time.monotonic_ns() - start) / 1_000_000.0


def write_fsync(path: Path, payload: bytes) -> float:
    start = time.monotonic_ns()
    fd = os.open(path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    try:
        view = memoryview(payload)
        total = 0
        while total < len(payload):
            total += os.write(fd, view[total:])
        if hasattr(os, "fdatasync"):
            os.fdatasync(fd)
        else:
            os.fsync(fd)
    finally:
        os.close(fd)
    return (time.monotonic_ns() - start) / 1_000_000.0


def file_set_summary(root: Path, pattern: str = "*") -> dict[str, Any]:
    files = sorted(path for path in root.glob(pattern) if path.is_file())
    total_bytes = sum(path.stat().st_size for path in files)
    return {
        "files": len(files),
        "total_bytes": total_bytes,
        "total_mib": total_bytes / (1024.0 * 1024.0),
        "sha256_first": sha256_path(files[0]) if files else None,
        "sha256_last": sha256_path(files[-1]) if files else None,
    }


def gstreamer_frame_ingest(mount_dir: Path, frames: int, width: int, height: int) -> dict[str, Any]:
    out_dir = mount_dir / "gstreamer_frames"
    out_dir.mkdir(exist_ok=True)
    fsync_directory(out_dir)
    command = [
        "gst-launch-1.0",
        "-q",
        "videotestsrc",
        f"num-buffers={frames}",
        "pattern=smpte",
        "!",
        f"video/x-raw,width={width},height={height},framerate=30/1",
        "!",
        "videoconvert",
        "!",
        "jpegenc",
        "!",
        "multifilesink",
        f"location={out_dir / 'frame-%05d.jpg'}",
    ]
    start = time.monotonic_ns()
    proc = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, check=False, timeout=60)
    wall_ms = (time.monotonic_ns() - start) / 1_000_000.0
    dir_fsync_ms = fsync_directory(out_dir)
    summary = file_set_summary(out_dir, "*.jpg")
    return {
        "workload": "gstreamer_multimedia_frame_ingest",
        "category": "video/multimedia ingest",
        "framework": "GStreamer videotestsrc/jpegenc/multifilesink",
        "command": command,
        "returncode": proc.returncode,
        "stderr_tail": proc.stderr[-400:],
        "frames_requested": frames,
        "resolution": [width, height],
        "wall_ms": wall_ms,
        "directory_fsync_ms": dir_fsync_ms,
        "throughput_mib_s": summary["total_mib"] / (wall_ms / 1000.0) if wall_ms > 0 else 0.0,
        "summary": summary,
        "pass": proc.returncode == 0 and summary["files"] == frames,
    }


def ffmpeg_svt_av1_encode(mount_dir: Path, frames: int, width: int, height: int) -> dict[str, Any]:
    out_dir = mount_dir / "encoded_video"
    out_dir.mkdir(exist_ok=True)
    fsync_directory(out_dir)
    out_path = out_dir / "edge-stream-av1.mkv"
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate=30",
        "-frames:v",
        str(frames),
        "-c:v",
        "libsvtav1",
        "-preset",
        "12",
        "-crf",
        "38",
        str(out_path),
    ]
    start = time.monotonic_ns()
    proc = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, check=False, timeout=120)
    wall_ms = (time.monotonic_ns() - start) / 1_000_000.0
    fd = os.open(out_path, os.O_RDONLY) if out_path.exists() else -1
    sync_ms = 0.0
    if fd >= 0:
        sync_start = time.monotonic_ns()
        os.fsync(fd)
        os.close(fd)
        sync_ms = (time.monotonic_ns() - sync_start) / 1_000_000.0
    dir_fsync_ms = fsync_directory(out_dir)
    summary = file_set_summary(out_dir, "*.mkv")
    return {
        "workload": "ffmpeg_svt_av1_video_encode",
        "category": "video encode/stream archive",
        "framework": "FFmpeg libsvtav1 encoder",
        "command": command,
        "returncode": proc.returncode,
        "stderr_tail": proc.stderr[-600:],
        "frames_requested": frames,
        "resolution": [width, height],
        "wall_ms": wall_ms,
        "file_fsync_ms": sync_ms,
        "directory_fsync_ms": dir_fsync_ms,
        "throughput_mib_s": summary["total_mib"] / (wall_ms / 1000.0) if wall_ms > 0 else 0.0,
        "summary": summary,
        "pass": proc.returncode == 0 and summary["files"] == 1 and summary["total_bytes"] > 0,
    }


def opencv_frame_archive(mount_dir: Path, frames: int, width: int, height: int) -> dict[str, Any]:
    out_dir = mount_dir / "opencv_frames"
    out_dir.mkdir(exist_ok=True)
    fsync_directory(out_dir)
    rng = np.random.default_rng(42)
    latencies: list[float] = []
    start = time.monotonic_ns()
    for index in range(frames):
        base = np.zeros((height, width, 3), dtype=np.uint8)
        base[:, :, 0] = (index * 7) % 255
        base[:, :, 1] = np.linspace(0, 255, width, dtype=np.uint8)
        base[:, :, 2] = rng.integers(0, 255, size=(height, width), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", base, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise RuntimeError("OpenCV JPEG encoding failed")
        latencies.append(write_fsync(out_dir / f"opencv-{index:05d}.jpg", encoded.tobytes()))
    wall_ms = (time.monotonic_ns() - start) / 1_000_000.0
    dir_fsync_ms = fsync_directory(out_dir)
    summary = file_set_summary(out_dir, "*.jpg")
    return {
        "workload": "opencv_frame_archive",
        "category": "vision preprocessing/frame archive",
        "framework": "OpenCV JPEG encode + mounted fsync",
        "frames_requested": frames,
        "resolution": [width, height],
        "write_fsync_latency": summarize_ms(latencies),
        "wall_ms": wall_ms,
        "directory_fsync_ms": dir_fsync_ms,
        "throughput_mib_s": summary["total_mib"] / (wall_ms / 1000.0) if wall_ms > 0 else 0.0,
        "summary": summary,
        "pass": summary["files"] == frames,
    }


def mcap_sensor_bag(mount_dir: Path, segments: int, samples: int, channels: int) -> dict[str, Any]:
    out_dir = mount_dir / "mcap_sensor_bag"
    out_dir.mkdir(exist_ok=True)
    fsync_directory(out_dir)
    bag_path = out_dir / "autoware-style-sensors.mcap"
    rng = np.random.default_rng(7)
    start = time.monotonic_ns()
    with bag_path.open("wb") as fp:
        writer = Writer(fp)
        writer.start()
        schema_id = writer.register_schema(
            name="aegisq.edge.SensorSegment",
            encoding="jsonschema",
            data=json.dumps({
                "type": "object",
                "properties": {
                    "segment": {"type": "integer"},
                    "samples": {"type": "integer"},
                    "channels": {"type": "integer"},
                    "payload_sha256": {"type": "string"},
                },
            }).encode("utf-8"),
        )
        channel_id = writer.register_channel(
            topic="/sensors/imu_lidar_segments",
            message_encoding="application/octet-stream",
            schema_id=schema_id,
            metadata={"source": "aegisq-mounted-edge-suite"},
        )
        for index in range(segments):
            timestamps = np.arange(samples, dtype=np.float64).reshape(-1, 1)
            readings = rng.normal(size=(samples, channels)).astype(np.float32)
            payload = np.hstack([timestamps.astype(np.float32), readings]).tobytes()
            now_ns = time.time_ns()
            writer.add_message(
                channel_id=channel_id,
                log_time=now_ns,
                publish_time=now_ns,
                sequence=index,
                data=payload,
            )
        writer.finish()
        fp.flush()
        os.fsync(fp.fileno())
    wall_ms = (time.monotonic_ns() - start) / 1_000_000.0
    dir_fsync_ms = fsync_directory(out_dir)
    summary = file_set_summary(out_dir, "*.mcap")
    return {
        "workload": "mcap_sensor_bag",
        "category": "robotics/autoware-style sensor bag",
        "framework": "MCAP robotics log writer",
        "segments_requested": segments,
        "samples_per_segment": samples,
        "channels": channels,
        "wall_ms": wall_ms,
        "directory_fsync_ms": dir_fsync_ms,
        "throughput_mib_s": summary["total_mib"] / (wall_ms / 1000.0) if wall_ms > 0 else 0.0,
        "summary": summary,
        "pass": summary["files"] == 1 and summary["total_bytes"] > 0,
    }


def vector_spill_workload(mount_dir: Path, batches: int, vectors: int, dims: int) -> dict[str, Any]:
    out_dir = mount_dir / "vector_spill"
    out_dir.mkdir(exist_ok=True)
    fsync_directory(out_dir)
    rng = np.random.default_rng(19)
    latencies: list[float] = []
    start = time.monotonic_ns()
    for index in range(batches):
        matrix = rng.standard_normal((vectors, dims), dtype=np.float32)
        latencies.append(write_fsync(out_dir / f"embedding-batch-{index:04d}.f32", matrix.tobytes()))
    wall_ms = (time.monotonic_ns() - start) / 1_000_000.0
    dir_fsync_ms = fsync_directory(out_dir)
    summary = file_set_summary(out_dir, "*.f32")
    return {
        "workload": "feature_vector_spill",
        "category": "AI feature/vector spill",
        "framework": "NumPy float32 vector spill",
        "batches_requested": batches,
        "vectors_per_batch": vectors,
        "dims": dims,
        "write_fsync_latency": summarize_ms(latencies),
        "wall_ms": wall_ms,
        "directory_fsync_ms": dir_fsync_ms,
        "throughput_mib_s": summary["total_mib"] / (wall_ms / 1000.0) if wall_ms > 0 else 0.0,
        "summary": summary,
        "pass": summary["files"] == batches,
    }


def verify_after_remount(mount_dir: Path) -> dict[str, Any]:
    checks = {
        "gstreamer_frames": file_set_summary(mount_dir / "gstreamer_frames", "*.jpg"),
        "encoded_video": file_set_summary(mount_dir / "encoded_video", "*.mkv"),
        "opencv_frames": file_set_summary(mount_dir / "opencv_frames", "*.jpg"),
        "mcap_sensor_bag": file_set_summary(mount_dir / "mcap_sensor_bag", "*.mcap"),
        "vector_spill": file_set_summary(mount_dir / "vector_spill", "*.f32"),
    }
    return {"checks": checks, "pass": all(row["files"] > 0 for row in checks.values())}


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    if not FUSE_BIN.exists():
        raise SystemExit(f"missing build binary: {FUSE_BIN}")
    base = Path(tempfile.mkdtemp(prefix="aegisq-edge-data-suite-"))
    storage_dir = base / "storage"
    mount_dir = base / "mnt"
    storage_dir.mkdir()
    mount_dir.mkdir()
    handle: FuseHandle | None = None
    remount_handle: FuseHandle | None = None
    first_unmount: dict[str, Any] = {}
    second_unmount: dict[str, Any] = {}
    try:
        handle = start_fuse(storage_dir, mount_dir, args.out_dir, args.password)
        workloads = [
            gstreamer_frame_ingest(mount_dir, args.frames, args.width, args.height),
            ffmpeg_svt_av1_encode(mount_dir, args.encode_frames, args.width, args.height),
            opencv_frame_archive(mount_dir, args.frames, args.width, args.height),
            mcap_sensor_bag(mount_dir, args.sensor_segments, args.sensor_samples, args.sensor_channels),
            vector_spill_workload(mount_dir, args.vector_batches, args.vectors_per_batch, args.vector_dims),
        ]
        first_unmount = stop_fuse(handle, mount_dir)
        handle = None
        remount_handle = start_fuse(storage_dir, mount_dir, args.out_dir, args.password)
        remount = verify_after_remount(mount_dir)
        second_unmount = stop_fuse(remount_handle, mount_dir)
        remount_handle = None
        return {
            "schema": "aegisq.edge_data_intensive_suite.v1",
            "created_utc": now_utc(),
            "scope": [
                "Mounted Jetson-style data-intensive edge workload suite.",
                "Covers multimedia frame ingest, SVT-AV1 video encode output, OpenCV frame archive, robotics/sensor MCAP bags, and AI feature-vector spill.",
                "Not a DeepStream, Autoware, OpenALPR, ROS2, or MLPerf compliance result.",
            ],
            "fuse_bin": relpath(FUSE_BIN),
            "workloads": workloads,
            "remount_verify": remount,
            "unmount": {"first": first_unmount, "second": second_unmount},
            "overall_pass": (
                all(row.get("pass") is True for row in workloads)
                and remount.get("pass") is True
                and first_unmount.get("unmount_rc") == 0
                and second_unmount.get("unmount_rc") == 0
            ),
        }
    finally:
        if handle is not None:
            stop_fuse(handle, mount_dir)
        if remount_handle is not None:
            stop_fuse(remount_handle, mount_dir)
        if args.keep_work_dir:
            print(json.dumps({"kept_work_dir": str(base)}, sort_keys=True))
        else:
            shutil.rmtree(base, ignore_errors=True)


def write_markdown(result: dict[str, Any], path: Path) -> None:
    lines = [
        "# Edge Data-Intensive Suite",
        "",
        f"- Overall pass: `{str(result['overall_pass']).lower()}`",
        "",
        "| Workload | Category | Files | MiB | p99 ms | MiB/s |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in result["workloads"]:
        latency = row.get("write_fsync_latency", {})
        p99 = latency.get("p99_ms", row.get("wall_ms", 0.0))
        summary = row["summary"]
        lines.append(
            f"| `{row['workload']}` | {row['category']} | {summary['files']} | "
            f"{summary['total_mib']:.2f} | {p99:.2f} | {row['throughput_mib_s']:.2f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--encode-frames", type=int, default=90)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--sensor-segments", type=int, default=24)
    parser.add_argument("--sensor-samples", type=int, default=4096)
    parser.add_argument("--sensor-channels", type=int, default=12)
    parser.add_argument("--vector-batches", type=int, default=24)
    parser.add_argument("--vectors-per-batch", type=int, default=1024)
    parser.add_argument("--vector-dims", type=int, default=256)
    parser.add_argument("--keep-work-dir", action="store_true")
    parser.add_argument("--password", default=os.environ.get("PQC_MASTER_PASSWORD", "aegisq-validation-password"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = run_suite(args)
    json_path = args.out_dir / "edge_data_intensive_suite.json"
    md_path = args.out_dir / "edge_data_intensive_suite.md"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(result, md_path)
    print(json.dumps({
        "overall_pass": result["overall_pass"],
        "json": relpath(json_path),
        "markdown": relpath(md_path),
        "workloads": len(result["workloads"]),
    }, indent=2, sort_keys=True))
    return 0 if result["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
