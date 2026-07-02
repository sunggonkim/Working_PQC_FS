# AEGIS-Q Frozen Workload Contract Run

- Overall pass: `true`
- Contract ID: `aegisq-fs-frozen-v2-2026-06-27`
- Scope: AEGIS-Q-only warm-cache execution of the frozen filesystem workload contract.  Baseline modes and valid cold-cache rows are separate checklist items.
- File preparation valid: `true`
- Warm-cache valid repetitions: `5`
- Cold-cache status: `invalid_not_run`
- Comparison ready: `false`

## Warm-Cache Summary

- `throughput_mib_s` median `31.6192`, 95% CI [`31.4518`, `32.1811`]
- `latency_p50_us` median `20.864`, 95% CI [`18.304`, `21.12`]
- `latency_p95_us` median `23.168`, 95% CI [`22.912`, `23.424`]
- `latency_p99_us` median `25.472`, 95% CI [`25.216`, `25.728`]
- `latency_p99_9_us` median `39.68`, 95% CI [`38.144`, `43.264`]

## Retained Artifacts

- JSON summary: `artifacts/validation/frozen_aegisq_ablation_data/frozen_aegisq_contract.json`
- CSV repetitions: `artifacts/validation/frozen_aegisq_ablation_data/frozen_aegisq_repetitions.csv`
- File preparation: `artifacts/validation/frozen_aegisq_ablation_data/file_preparation.json`
- Raw fio directory: `artifacts/validation/frozen_aegisq_ablation_data/fio_raw`
- Mount logs: `artifacts/validation/frozen_aegisq_ablation_data/mount_logs`
- Platform manifest: `artifacts/validation/frozen_aegisq_ablation_data/platform_manifest.json`
- Thermal log: `artifacts/validation/frozen_aegisq_ablation_data/thermal_tegrastats.log`

## Non-Claims

- This is not a gocryptfs/fscrypt/dm-crypt/plaintext comparison.
- The cold-cache row is not reported as a result unless privileged cache dropping is available.
