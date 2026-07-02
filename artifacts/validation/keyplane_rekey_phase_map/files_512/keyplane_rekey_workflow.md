# Key-Plane Rekey Workflow

- Overall pass: `false`
- Files per mode: `512`
- GPU-vs-CPU speedup: `0.982`
- Measured repetitions: `3`
- Warmup runs: `1`

## Mode Summaries
- `cpu_only` runs=`3`, acceptable_runs=`3`, median_total_ms=`13.328`, ci95_total_ms=`[13.183, 14.041]`, median_throughput_files_s=`38416.5`
- `gpu_batch` runs=`3`, acceptable_runs=`0`, median_total_ms=`13.427`, ci95_total_ms=`[12.662, 397.598]`, median_throughput_files_s=`38131.6`
- `policy_fallback` runs=`3`, acceptable_runs=`0`, median_total_ms=`13.288`, ci95_total_ms=`[13.128, 13.659]`, median_throughput_files_s=`38530.4`

## Representative Modes
- `cpu_only` acceptable=`true`, events=`246`, files_refreshed=`512`, total_ms=`14.041`, throughput_files_s=`36464.6`, run_counts=`{'CPU': 246, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`
- `gpu_batch` acceptable=`false`, events=`17`, files_refreshed=`512`, total_ms=`397.598`, throughput_files_s=`1287.7`, run_counts=`{'CPU': 17, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 2}`
- `policy_fallback` acceptable=`false`, events=`256`, files_refreshed=`512`, total_ms=`13.128`, throughput_files_s=`39000.3`, run_counts=`{'CPU': 256, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`

## Scope
This artifact supports only a mounted open-file envelope-refresh workflow. It does not prove hardware-backed credential release, persistent PCR binding, or foreground QoS recovery.

## Methodology Metadata

- Run count meets headline minimum: `false`
- Full workload warmup retained: `true`
- CPU governor ready: `false`
- Thermal log nonempty: `true`
