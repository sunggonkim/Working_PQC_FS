# AEGIS-Q Frozen Workload Contract Run

- Overall pass: `false`
- Contract ID: `aegisq-fs-frozen-v2-2026-06-27`
- Scope: AEGIS-Q-only warm-cache execution of the frozen filesystem workload contract.  Baseline modes and valid cold-cache rows are separate checklist items.
- File preparation valid: `true`
- Warm-cache valid repetitions: `1`
- Cold-cache status: `invalid_not_run`
- Comparison ready: `false`

## Warm-Cache Summary

- `throughput_mib_s` median `18.0347`, 95% CI [`18.0347`, `18.0347`]
- `latency_p50_us` median `15.808`, 95% CI [`15.808`, `15.808`]
- `latency_p95_us` median `24.448`, 95% CI [`24.448`, `24.448`]
- `latency_p99_us` median `26.496`, 95% CI [`26.496`, `26.496`]
- `latency_p99_9_us` median `52.48`, 95% CI [`52.48`, `52.48`]

## Retained Artifacts

- JSON summary: `artifacts/validation/frozen_aegisq_o3_probe_strict/frozen_aegisq_contract.json`
- CSV repetitions: `artifacts/validation/frozen_aegisq_o3_probe_strict/frozen_aegisq_repetitions.csv`
- File preparation: `artifacts/validation/frozen_aegisq_o3_probe_strict/file_preparation.json`
- Raw fio directory: `artifacts/validation/frozen_aegisq_o3_probe_strict/fio_raw`
- Mount logs: `artifacts/validation/frozen_aegisq_o3_probe_strict/mount_logs`
- Platform manifest: `artifacts/validation/frozen_aegisq_o3_probe_strict/platform_manifest.json`
- Thermal log: `artifacts/validation/frozen_aegisq_o3_probe_strict/thermal_tegrastats.log`

## Non-Claims

- This is not a gocryptfs/fscrypt/dm-crypt/plaintext comparison.
- The cold-cache row is not reported as a result unless privileged cache dropping is available.
