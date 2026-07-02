# AEGIS-Q Frozen Workload Contract Run

- Overall pass: `true`
- Contract ID: `aegisq-fs-frozen-v2-2026-06-27`
- Scope: AEGIS-Q-only warm-cache execution of the frozen filesystem workload contract.  Baseline modes and valid cold-cache rows are separate checklist items.
- File preparation valid: `true`
- Warm-cache valid repetitions: `5`
- Cold-cache status: `invalid_not_run`
- Comparison ready: `false`

## Warm-Cache Summary

- `throughput_mib_s` median `8.755`, 95% CI [`8.1718`, `8.8236`]
- `latency_p50_us` median `15.808`, 95% CI [`15.68`, `17.024`]
- `latency_p95_us` median `31.872`, 95% CI [`30.336`, `33.024`]
- `latency_p99_us` median `36.096`, 95% CI [`34.56`, `36.608`]
- `latency_p99_9_us` median `45.312`, 95% CI [`41.728`, `60.672`]

## Retained Artifacts

- JSON summary: `artifacts/validation/frozen_aegisq_strict_contract/frozen_aegisq_contract.json`
- CSV repetitions: `artifacts/validation/frozen_aegisq_strict_contract/frozen_aegisq_repetitions.csv`
- File preparation: `artifacts/validation/frozen_aegisq_strict_contract/file_preparation.json`
- Raw fio directory: `artifacts/validation/frozen_aegisq_strict_contract/fio_raw`
- Mount logs: `artifacts/validation/frozen_aegisq_strict_contract/mount_logs`
- Platform manifest: `artifacts/validation/frozen_aegisq_strict_contract/platform_manifest.json`
- Thermal log: `artifacts/validation/frozen_aegisq_strict_contract/thermal_tegrastats.log`

## Non-Claims

- This is not a gocryptfs/fscrypt/dm-crypt/plaintext comparison.
- The cold-cache row is not reported as a result unless privileged cache dropping is available.
