#!/usr/bin/env python3
"""Probe lower-filesystem syscall behavior for the AEGIS-Q D/J/C contract.

The probe is intentionally narrow. It creates disposable loopback filesystems,
performs the same kind of data sidecar fdatasync, journal fdatasync,
checkpoint-xattr, and rename+directory-fsync operations that AEGIS-Q relies on,
then cleanly unmounts/remounts and checks visibility. This bounds practical
configuration risk; it is not a physical power-loss or drive-cache test.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "artifacts" / "validation" / "lowerfs_semantics_matrix"


FS_MATRIX = {
    "ext4": {
        "mkfs": ["mkfs.ext4", "-q", "-F"],
        "size_mib": 192,
    },
    "f2fs": {
        "mkfs": ["mkfs.f2fs", "-q", "-f"],
        "size_mib": 256,
    },
    "xfs": {
        "mkfs": ["mkfs.xfs", "-f", "-q"],
        "size_mib": 512,
    },
}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def run(
    argv: list[str],
    *,
    sudo_password: str | None = None,
    timeout_s: int = 60,
    cwd: Path | None = None,
) -> dict[str, Any]:
    cmd = argv
    input_text = None
    if sudo_password is not None:
        cmd = ["sudo", "-S", "-p", "", *argv]
        input_text = sudo_password + "\n"
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd or ROOT),
            input=input_text,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            check=False,
        )
        return {
            "argv": ["sudo", *argv] if sudo_password is not None else argv,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "argv": ["sudo", *argv] if sudo_password is not None else argv,
            "returncode": None,
            "timeout": True,
            "stdout": (exc.stdout or "").strip(),
            "stderr": (exc.stderr or "").strip(),
        }


def kernel_config_values() -> dict[str, str]:
    keys = {
        "ext4": "CONFIG_EXT4_FS",
        "f2fs": "CONFIG_F2FS_FS",
        "xfs": "CONFIG_XFS_FS",
    }
    values = {fs: "missing" for fs in keys}
    candidates = [Path("/proc/config.gz"), Path("/boot") / f"config-{os.uname().release}"]
    text = ""
    for path in candidates:
        try:
            if path.suffix == ".gz":
                import gzip

                text = gzip.decompress(path.read_bytes()).decode(
                    "utf-8", errors="replace")
            else:
                text = path.read_text(encoding="utf-8", errors="replace")
            break
        except OSError:
            continue
    for fs, key in keys.items():
        if f"{key}=y" in text:
            values[fs] = "y"
        elif f"{key}=m" in text:
            values[fs] = "m"
        elif f"# {key} is not set" in text:
            values[fs] = "not_set"
    return values


def fdatasync_write(path: Path, data: bytes) -> None:
    with path.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fdatasync(fh.fileno())


def fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def perform_probe_writes(mnt: Path) -> dict[str, Any]:
    work = mnt / "aegisq_probe"
    work.mkdir(exist_ok=True)
    marker = work / "payload.bin"
    data = work / "payload.bin.pqcdata"
    journal = work / "payload.bin.pqcmeta"
    renamed = work / "renamed.bin"
    tmp = work / "renamed.tmp"
    checkpoint = b"C" * 80
    logical_size = (4096).to_bytes(8, "little")

    marker.write_bytes(b"marker")
    fdatasync_write(data, b"D" * 4096)
    fdatasync_write(journal, b"J" * 96)
    os.setxattr(marker, b"user.pqc_checkpoint", checkpoint)
    os.setxattr(marker, b"user.pqc_logical_size", logical_size)
    fsync_file(marker)

    tmp.write_bytes(b"rename")
    fsync_file(tmp)
    tmp.rename(renamed)
    fsync_dir(work)

    return {
        "write_phase": {
            "data_fdatasync": True,
            "journal_fdatasync": True,
            "checkpoint_xattr_set": True,
            "logical_size_xattr_set": True,
            "marker_fsync": True,
            "rename_then_directory_fsync": True,
        },
        "expected": {
            "data_sha256_len": len(b"D" * 4096),
            "journal_len": 96,
            "checkpoint_len": len(checkpoint),
            "logical_size": 4096,
        },
    }


def verify_probe_writes(mnt: Path) -> dict[str, Any]:
    work = mnt / "aegisq_probe"
    marker = work / "payload.bin"
    data = work / "payload.bin.pqcdata"
    journal = work / "payload.bin.pqcmeta"
    renamed = work / "renamed.bin"

    result: dict[str, Any] = {}
    try:
        result["data_visible"] = data.read_bytes() == b"D" * 4096
    except OSError as exc:
        result["data_visible"] = False
        result["data_error"] = str(exc)
    try:
        result["journal_visible"] = journal.read_bytes() == b"J" * 96
    except OSError as exc:
        result["journal_visible"] = False
        result["journal_error"] = str(exc)
    try:
        result["checkpoint_xattr_visible"] = (
            os.getxattr(marker, b"user.pqc_checkpoint") == b"C" * 80
        )
        result["logical_size_xattr_visible"] = (
            int.from_bytes(os.getxattr(marker, b"user.pqc_logical_size"), "little")
            == 4096
        )
    except OSError as exc:
        result["checkpoint_xattr_visible"] = False
        result["logical_size_xattr_visible"] = False
        result["xattr_error"] = str(exc)
    try:
        result["rename_visible"] = renamed.read_bytes() == b"rename"
    except OSError as exc:
        result["rename_visible"] = False
        result["rename_error"] = str(exc)
    result["all_visible_after_clean_remount"] = all(
        bool(result.get(key))
        for key in (
            "data_visible",
            "journal_visible",
            "checkpoint_xattr_visible",
            "logical_size_xattr_visible",
            "rename_visible",
        )
    )
    return result


def probe_one(fs_name: str, cfg: dict[str, Any], root: Path,
              sudo_password: str | None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "filesystem": fs_name,
        "size_mib": cfg["size_mib"],
        "claim_scope": (
            "clean unmount/remount syscall-visibility probe; not physical "
            "power-loss, kernel-crash, or drive-cache certification"
        ),
    }
    mkfs_tool = cfg["mkfs"][0]
    if shutil.which(mkfs_tool) is None:
        row.update({"status": "tool_missing", "pass": False, "missing_tool": mkfs_tool})
        return row

    img = root / f"{fs_name}.img"
    mnt = root / f"{fs_name}.mnt"
    mnt.mkdir(parents=True, exist_ok=True)
    with img.open("wb") as fh:
        fh.truncate(int(cfg["size_mib"]) * 1024 * 1024)

    loopdev = ""
    steps: list[dict[str, Any]] = []
    try:
        losetup = run(["losetup", "--find", "--show", str(img)],
                      sudo_password=sudo_password)
        steps.append({"name": "losetup", "result": losetup})
        if losetup.get("returncode") != 0:
            row.update({"status": "losetup_failed", "pass": False, "steps": steps})
            return row
        loopdev = str(losetup.get("stdout", "")).splitlines()[-1].strip()

        mkfs = run([*cfg["mkfs"], loopdev], sudo_password=sudo_password,
                   timeout_s=120)
        steps.append({"name": "mkfs", "result": mkfs})
        if mkfs.get("returncode") != 0:
            row.update({"status": "mkfs_failed", "pass": False, "steps": steps})
            return row

        mount = run(["mount", loopdev, str(mnt)], sudo_password=sudo_password)
        steps.append({"name": "mount", "result": mount})
        if mount.get("returncode") != 0:
            stderr = str(mount.get("stderr") or "")
            status = (
                "kernel_unsupported"
                if "unknown filesystem type" in stderr
                else "mount_failed"
            )
            row.update({"status": status, "pass": None, "steps": steps})
            return row

        chown = run(["chown", f"{os.getuid()}:{os.getgid()}", str(mnt)],
                    sudo_password=sudo_password)
        steps.append({"name": "chown_mount", "result": chown})
        if chown.get("returncode") != 0:
            row.update({"status": "chown_failed", "pass": False, "steps": steps})
            return row

        findmnt = run(["findmnt", "-T", str(mnt), "-no", "FSTYPE,OPTIONS"])
        steps.append({"name": "findmnt", "result": findmnt})
        row["mounted_as"] = findmnt.get("stdout", "")

        row["write_probe"] = perform_probe_writes(mnt)

        umount1 = run(["umount", str(mnt)], sudo_password=sudo_password)
        steps.append({"name": "umount_after_write", "result": umount1})
        if umount1.get("returncode") != 0:
            row.update({"status": "umount_after_write_failed", "pass": False,
                        "steps": steps})
            return row

        mount2 = run(["mount", loopdev, str(mnt)], sudo_password=sudo_password)
        steps.append({"name": "remount", "result": mount2})
        if mount2.get("returncode") != 0:
            row.update({"status": "remount_failed", "pass": False, "steps": steps})
            return row
        chown2 = run(["chown", f"{os.getuid()}:{os.getgid()}", str(mnt)],
                     sudo_password=sudo_password)
        steps.append({"name": "chown_remount", "result": chown2})

        row["verify_after_clean_remount"] = verify_probe_writes(mnt)
        row["status"] = "measured"
        row["pass"] = bool(row["verify_after_clean_remount"].get(
            "all_visible_after_clean_remount"))
        row["steps"] = steps
        return row
    finally:
        run(["umount", str(mnt)], sudo_password=sudo_password, timeout_s=20)
        if loopdev:
            run(["losetup", "-d", loopdev], sudo_password=sudo_password,
                timeout_s=20)


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Lower Filesystem Semantics Matrix",
        "",
        f"- Generated: `{report['timestamp_utc']}`",
        f"- Overall pass: `{str(report['overall_pass']).lower()}`",
        f"- Scope: {report['scope']}",
        f"- Kernel: `{report['kernel']['release']}` `{report['kernel']['machine']}`",
        f"- Kernel config: `ext4={report['kernel']['config']['ext4']}`, `f2fs={report['kernel']['config']['f2fs']}`, `xfs={report['kernel']['config']['xfs']}`",
        "",
        "| Filesystem | Status | Data fdatasync | Journal fdatasync | Checkpoint xattr | Rename+dir fsync | Verdict |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in report["filesystems"]:
        verify = row.get("verify_after_clean_remount") or {}
        measured = row.get("status") == "measured"
        lines.append(
            "| {fs} | {status} | {data} | {journal} | {xattr} | {rename} | {verdict} |".format(
                fs=row["filesystem"],
                status=row.get("status"),
                data="yes" if verify.get("data_visible") else ("n/a" if not measured else "no"),
                journal="yes" if verify.get("journal_visible") else ("n/a" if not measured else "no"),
                xattr="yes" if verify.get("checkpoint_xattr_visible") else ("n/a" if not measured else "no"),
                rename="yes" if verify.get("rename_visible") else ("n/a" if not measured else "no"),
                verdict="pass" if row.get("pass") else (
                    "not supported on this kernel"
                    if row.get("status") == "kernel_unsupported"
                    else "not measured/pass"
                ),
            )
        )
    lines.extend([
        "",
        "This matrix bounds normal syscall and clean-remount behavior only. It does not certify physical power loss, drive-cache flush behavior, kernel crash timing, or every mount-option combination.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sudo-password-stdin", action="store_true")
    parser.add_argument("--keep-workdir", action="store_true")
    args = parser.parse_args()

    sudo_password = None
    if args.sudo_password_stdin:
        sudo_password = sys.stdin.readline().rstrip("\n")
    elif os.environ.get("AEGISQ_SUDO_PASSWORD"):
        sudo_password = os.environ["AEGISQ_SUDO_PASSWORD"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    work_parent = Path(tempfile.mkdtemp(prefix="aegisq_lowerfs_matrix_"))
    try:
        rows = [
            probe_one(fs_name, cfg, work_parent, sudo_password)
            for fs_name, cfg in FS_MATRIX.items()
        ]
        report = {
            "artifact": "lowerfs_semantics_matrix",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "scope": (
                "disposable loopback filesystems; data fdatasync, journal "
                "fdatasync, checkpoint/logical-size xattrs, rename, directory "
                "fsync, and clean unmount/remount visibility"
            ),
        "kernel": {
            "release": os.uname().release,
            "machine": os.uname().machine,
            "config": kernel_config_values(),
        },
        "measured_filesystems_pass": all(
            row.get("pass") for row in rows if row.get("status") == "measured"
        ),
        "matrix_complete": all(
            row.get("status") in {"measured", "kernel_unsupported", "tool_missing"}
            for row in rows
        ),
        "overall_pass": (
            any(row.get("status") == "measured" for row in rows)
            and all(row.get("pass") for row in rows if row.get("status") == "measured")
            and all(
                row.get("status") in {"measured", "kernel_unsupported", "tool_missing"}
                for row in rows
            )
        ),
            "filesystems": rows,
            "claim_guard": (
                "Use as practical lower-filesystem compatibility evidence only. "
                "Do not claim power-loss certification, kernel-crash ordering, "
                "device-cache durability, or full POSIX crash semantics."
            ),
        }
        json_path = args.out_dir / "lowerfs_semantics_matrix.json"
        md_path = args.out_dir / "lowerfs_semantics_matrix.md"
        json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
        write_markdown(report, md_path)
        print(json.dumps({
            "overall_pass": report["overall_pass"],
            "json": rel(json_path),
            "markdown": rel(md_path),
            "filesystems": [
                {
                    "filesystem": row["filesystem"],
                    "status": row.get("status"),
                    "pass": row.get("pass"),
                }
                for row in rows
            ],
        }, indent=2, sort_keys=True))
        return 0 if report["overall_pass"] else 1
    finally:
        if args.keep_workdir:
            print(f"kept_workdir={work_parent}")
        else:
            shutil.rmtree(work_parent, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
