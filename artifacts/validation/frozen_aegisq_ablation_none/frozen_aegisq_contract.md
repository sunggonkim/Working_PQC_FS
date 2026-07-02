# AEGIS-Q Frozen Workload Contract Run

- Overall pass: `true`
- Contract ID: `aegisq-fs-frozen-v2-2026-06-27`
- Scope: AEGIS-Q-only warm-cache execution of the frozen filesystem workload contract.  Baseline modes and valid cold-cache rows are separate checklist items.
- File preparation valid: `true`
- Warm-cache valid repetitions: `5`
- Cold-cache status: `invalid_not_run`
- Comparison ready: `false`

## Warm-Cache Summary

- `throughput_mib_s` median `101.903`, 95% CI [`101.584`, `104.325`]
- `latency_p50_us` median `21.888`, 95% CI [`21.632`, `21.888`]
- `latency_p95_us` median `23.68`, 95% CI [`23.168`, `23.68`]
- `latency_p99_us` median `29.056`, 95% CI [`25.984`, `29.568`]
- `latency_p99_9_us` median `199.68`, 95% CI [`44.8`, `254.976`]

## Retained Artifacts

- JSON summary: `artifacts/validation/frozen_aegisq_ablation_none/frozen_aegisq_contract.json`
- CSV repetitions: `artifacts/validation/frozen_aegisq_ablation_none/frozen_aegisq_repetitions.csv`
- File preparation: `artifacts/validation/frozen_aegisq_ablation_none/file_preparation.json`
- Raw fio directory: `artifacts/validation/frozen_aegisq_ablation_none/fio_raw`
- Mount logs: `artifacts/validation/frozen_aegisq_ablation_none/mount_logs`
- Platform manifest: `artifacts/validation/frozen_aegisq_ablation_none/platform_manifest.json`
- Thermal log: `artifacts/validation/frozen_aegisq_ablation_none/thermal_tegrastats.log`

## Non-Claims

- This is not a gocryptfs/fscrypt/dm-crypt/plaintext comparison.
- The cold-cache row is not reported as a result unless privileged cache dropping is available.
