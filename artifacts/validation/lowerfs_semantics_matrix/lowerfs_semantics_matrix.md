# Lower Filesystem Semantics Matrix

- Generated: `2026-07-02T22:08:43.253924+00:00`
- Overall pass: `true`
- Scope: disposable loopback filesystems; data fdatasync, journal fdatasync, checkpoint/logical-size xattrs, rename, directory fsync, and clean unmount/remount visibility
- Kernel: `6.8.12-tegra` `aarch64`
- Kernel config: `ext4=y`, `f2fs=not_set`, `xfs=not_set`

| Filesystem | Status | Data fdatasync | Journal fdatasync | Checkpoint xattr | Rename+dir fsync | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ext4 | measured | yes | yes | yes | yes | pass |
| f2fs | kernel_unsupported | n/a | n/a | n/a | n/a | not supported on this kernel |
| xfs | kernel_unsupported | n/a | n/a | n/a | n/a | not supported on this kernel |

This matrix bounds normal syscall and clean-remount behavior only. It does not certify physical power loss, drive-cache flush behavior, kernel crash timing, or every mount-option combination.
