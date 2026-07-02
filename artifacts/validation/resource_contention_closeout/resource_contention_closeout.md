# Resource/Contention Closeout

- Overall pass: `true`
- Repetitions: `3`
- Runtime per row: `4.0` s plus `1.0` s ramp

## Mixed 70/30 and Overheads

| Case | Throughput MiB/s | p99 us | Daemon CPU % core | Daemon RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| baseline_70_30 | 17.78 | 27.01 | 14.69 | 88.98 |
| telemetry_poll_20ms | 17.98 | 27.26 | 14.70 | 88.99 |
| throttle_low_pressure | 17.90 | 27.52 | 14.89 | 75.05 |

## Footprint

| Case | Data sidecar MiB | Journal sidecar MiB | xattr KiB | Managed data-plane bytes | GPU bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline_70_30 | 141.98 | 5.17 | 0.20 | 0 | 0 |
| telemetry_poll_20ms | 143.35 | 5.23 | 0.20 | 0 | 0 |
| throttle_low_pressure | 143.05 | 5.22 | 0.20 | 0 | 0 |

## Read After Remount

| Row | Read MiB/s | Read p99 us | Writer MiB/s | Daemon CPU % core | Daemon RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| read_only_after_remount | 184.84 | 24.19 | 0.00 | 61.98 | 71.80 |
| read_with_writer_after_remount | 185.72 | 29.31 | 5.89 | 73.13 | 98.92 |

## Interpretation Guard

- Managed data-plane bytes are reported as zero for these mounted rows because the foreground AES-GCM data plane is CPU-first; rows with shutdown scheduler summaries report zero GPU bytes.
- The read rows are post-remount/authenticated-read rows, not a physical power-loss certification.
