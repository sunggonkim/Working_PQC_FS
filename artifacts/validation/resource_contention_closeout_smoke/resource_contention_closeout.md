# Resource/Contention Closeout

- Overall pass: `true`
- Repetitions: `1`
- Runtime per row: `1.0` s plus `0.0` s ramp

## Mixed 70/30 and Overheads

| Case | Throughput MiB/s | p99 us | Daemon CPU % core | Daemon RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| baseline_70_30 | 16.96 | 27.26 | 11.52 | 65.12 |
| telemetry_poll_20ms | 17.19 | 26.75 | 11.52 | 65.26 |
| throttle_low_pressure | 17.06 | 26.75 | 11.52 | 65.93 |

## Footprint

| Case | Data sidecar MiB | Journal sidecar MiB | xattr KiB | Managed data-plane bytes | GPU bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline_70_30 | 13.28 | 0.44 | 0.20 | 0 | 0 |
| telemetry_poll_20ms | 13.35 | 0.44 | 0.20 | 0 | 0 |
| throttle_low_pressure | 13.30 | 0.44 | 0.20 | 0 | 0 |

## Read After Remount

| Row | Read MiB/s | Read p99 us | Writer MiB/s | Daemon CPU % core | Daemon RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| read_only_after_remount | 186.86 | 22.40 | 0.00 | 50.70 | 64.06 |
| read_with_writer_after_remount | 192.88 | 35.58 | 5.71 | 58.32 | 67.80 |

## Interpretation Guard

- Managed data-plane bytes are reported as zero for these mounted rows because the foreground AES-GCM data plane is CPU-first and scheduler stats report zero GPU bytes.
- The read rows are post-remount/authenticated-read rows, not a physical power-loss certification.
