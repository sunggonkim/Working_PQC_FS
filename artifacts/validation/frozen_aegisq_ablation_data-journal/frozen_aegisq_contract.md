# AEGIS-Q Frozen Workload Contract Run

- Overall pass: `true`
- Contract ID: `aegisq-fs-frozen-v2-2026-06-27`
- Scope: AEGIS-Q-only warm-cache execution of the frozen filesystem workload contract.  Baseline modes and valid cold-cache rows are separate checklist items.
- File preparation valid: `true`
- Warm-cache valid repetitions: `5`
- Cold-cache status: `invalid_not_run`
- Comparison ready: `false`

## Warm-Cache Summary

- `throughput_mib_s` median `18.7386`, 95% CI [`16.5042`, `18.8129`]
- `latency_p50_us` median `15.936`, 95% CI [`14.528`, `16.32`]
- `latency_p95_us` median `24.704`, 95% CI [`22.912`, `24.96`]
- `latency_p99_us` median `27.008`, 95% CI [`25.984`, `27.008`]
- `latency_p99_9_us` median `42.24`, 95% CI [`39.68`, `50.944`]

## Retained Artifacts

- JSON summary: `artifacts/validation/frozen_aegisq_ablation_data-journal/frozen_aegisq_contract.json`
- CSV repetitions: `artifacts/validation/frozen_aegisq_ablation_data-journal/frozen_aegisq_repetitions.csv`
- File preparation: `artifacts/validation/frozen_aegisq_ablation_data-journal/file_preparation.json`
- Raw fio directory: `artifacts/validation/frozen_aegisq_ablation_data-journal/fio_raw`
- Mount logs: `artifacts/validation/frozen_aegisq_ablation_data-journal/mount_logs`
- Platform manifest: `artifacts/validation/frozen_aegisq_ablation_data-journal/platform_manifest.json`
- Thermal log: `artifacts/validation/frozen_aegisq_ablation_data-journal/thermal_tegrastats.log`

## Non-Claims

- This is not a gocryptfs/fscrypt/dm-crypt/plaintext comparison.
- The cold-cache row is not reported as a result unless privileged cache dropping is available.
