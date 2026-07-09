# SQLite Kernel QoS Baseline

- Overall pass: `true`
- Verdict: `measured`
- Control: `systemd_latency`
- Repetitions: `3`
- Scope: first kernel-control baseline for SQLite foreground p99 under mounted secure-storage pressure.
- Non-claim: this is not yet the full Gate B3 two-baseline comparison.

## Summary

- Foreground p99 median ms: `9.41990844`
- Deadline misses median: `0.0`
- Background throughput median MB/s: `21.65811090797503`
- Kernel-control successful rows: `3/3`

## Repetition Rows

| repetition | acceptable | p99 ms | deadline misses | bg MB/s |
|---:|---:|---:|---:|---:|
| 0 | `true` | 8.170969020000001 | 0 | 22.608148605067203 |
| 1 | `true` | 9.41990844 | 0 | 21.65811090797503 |
| 2 | `true` | 10.65597753 | 1 | 21.144429181682728 |

## Raw Logs

- repetition `0`: `artifacts/validation/sqlite_kernel_qos_latency/rep_00/kernel_systemd_latency/mode_summary.json`
- repetition `1`: `artifacts/validation/sqlite_kernel_qos_latency/rep_01/kernel_systemd_latency/mode_summary.json`
- repetition `2`: `artifacts/validation/sqlite_kernel_qos_latency/rep_02/kernel_systemd_latency/mode_summary.json`
