# AEGIS-Q Frozen Workload Contract Run

- Overall pass: `false`
- Contract ID: `aegisq-fs-frozen-v2-2026-06-27`
- Scope: AEGIS-Q-only warm-cache execution of the frozen filesystem workload contract.  Baseline modes and valid cold-cache rows are separate checklist items.
- File preparation valid: `true`
- Warm-cache valid repetitions: `1`
- Cold-cache status: `invalid_not_run`
- Comparison ready: `false`

## Warm-Cache Summary

- `throughput_mib_s` median `112.288`, 95% CI [`112.288`, `112.288`]
- `latency_p50_us` median `15.296`, 95% CI [`15.296`, `15.296`]
- `latency_p95_us` median `23.68`, 95% CI [`23.68`, `23.68`]
- `latency_p99_us` median `35.584`, 95% CI [`35.584`, `35.584`]
- `latency_p99_9_us` median `66.048`, 95% CI [`66.048`, `66.048`]

## Retained Artifacts

- JSON summary: `artifacts/validation/frozen_aegisq_o3_probe_none/frozen_aegisq_contract.json`
- CSV repetitions: `artifacts/validation/frozen_aegisq_o3_probe_none/frozen_aegisq_repetitions.csv`
- File preparation: `artifacts/validation/frozen_aegisq_o3_probe_none/file_preparation.json`
- Raw fio directory: `artifacts/validation/frozen_aegisq_o3_probe_none/fio_raw`
- Mount logs: `artifacts/validation/frozen_aegisq_o3_probe_none/mount_logs`
- Platform manifest: `artifacts/validation/frozen_aegisq_o3_probe_none/platform_manifest.json`
- Thermal log: `artifacts/validation/frozen_aegisq_o3_probe_none/thermal_tegrastats.log`

## Non-Claims

- This is not a gocryptfs/fscrypt/dm-crypt/plaintext comparison.
- The cold-cache row is not reported as a result unless privileged cache dropping is available.
