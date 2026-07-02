# Key-Plane Rekey Workflow

- Overall pass: `true`
- Files per mode: `2048`
- GPU-vs-CPU speedup: `2.867`
- Measured repetitions: `3`
- Warmup runs: `1`

## Mode Summaries
- `cpu_only` runs=`3`, acceptable_runs=`3`, median_total_ms=`44.809`, ci95_total_ms=`[44.460, 45.070]`, median_throughput_files_s=`45705.4`
- `gpu_batch` runs=`3`, acceptable_runs=`3`, median_total_ms=`15.511`, ci95_total_ms=`[15.505, 15.975]`, median_throughput_files_s=`132031.9`
- `policy_fallback` runs=`3`, acceptable_runs=`3`, median_total_ms=`44.981`, ci95_total_ms=`[44.444, 45.087]`, median_throughput_files_s=`45530.0`

## Representative Modes
- `cpu_only` acceptable=`true`, events=`1`, files_refreshed=`2048`, total_ms=`44.809`, throughput_files_s=`45705.4`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`
- `gpu_batch` acceptable=`true`, events=`1`, files_refreshed=`2048`, total_ms=`15.511`, throughput_files_s=`132031.9`, run_counts=`{'CPU': 0, 'GPU': 1}`, admission_targets=`{'CPU': 0, 'GPU': 1}`
- `policy_fallback` acceptable=`true`, events=`1`, files_refreshed=`2048`, total_ms=`44.444`, throughput_files_s=`46080.3`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 1, 'GPU': 0}`

## Scope
This artifact supports only a mounted open-file envelope-refresh workflow. It does not prove hardware-backed credential release, persistent PCR binding, or foreground QoS recovery.

## Methodology Metadata

- Run count meets headline minimum: `false`
- Full workload warmup retained: `true`
- CPU governor ready: `false`
- Thermal log nonempty: `true`
