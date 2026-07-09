# SQLite Kernel QoS Baseline

- Overall pass: `true`
- Verdict: `measured`
- Control: `systemd_write_bw`
- Repetitions: `3`
- Scope: first kernel-control baseline for SQLite foreground p99 under mounted secure-storage pressure.
- Non-claim: this is not yet the full Gate B3 two-baseline comparison.

## Summary

- Foreground p99 median ms: `8.58605402`
- Deadline misses median: `0.0`
- Background throughput median MB/s: `22.816728084344657`
- Kernel-control successful rows: `3/3`

## Repetition Rows

| repetition | acceptable | p99 ms | deadline misses | bg MB/s |
|---:|---:|---:|---:|---:|
| 0 | `true` | 8.0867669 | 0 | 22.816728084344657 |
| 1 | `true` | 8.58605402 | 0 | 21.98402916364962 |
| 2 | `true` | 9.005095979999998 | 0 | 23.09489348947641 |

## Raw Logs

- repetition `0`: `artifacts/validation/sqlite_kernel_qos_write_bw/rep_00/kernel_systemd_write_bw/mode_summary.json`
- repetition `1`: `artifacts/validation/sqlite_kernel_qos_write_bw/rep_01/kernel_systemd_write_bw/mode_summary.json`
- repetition `2`: `artifacts/validation/sqlite_kernel_qos_write_bw/rep_02/kernel_systemd_write_bw/mode_summary.json`
