# Key-Plane Rekey Workflow

- Overall pass: `false`
- Files per mode: `128`
- GPU-vs-CPU speedup: `0.845`
- Measured repetitions: `3`
- Warmup runs: `1`

## Mode Summaries
- `cpu_only` runs=`3`, acceptable_runs=`3`, median_total_ms=`2.932`, ci95_total_ms=`[2.875, 3.000]`, median_throughput_files_s=`43653.2`
- `gpu_batch` runs=`3`, acceptable_runs=`3`, median_total_ms=`3.470`, ci95_total_ms=`[3.423, 4.320]`, median_throughput_files_s=`36884.4`
- `policy_fallback` runs=`3`, acceptable_runs=`3`, median_total_ms=`3.027`, ci95_total_ms=`[2.969, 3.042]`, median_throughput_files_s=`42288.9`

## Representative Modes
- `cpu_only` acceptable=`true`, events=`1`, files_refreshed=`128`, total_ms=`2.875`, throughput_files_s=`44523.3`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`
- `gpu_batch` acceptable=`true`, events=`1`, files_refreshed=`128`, total_ms=`4.320`, throughput_files_s=`29627.6`, run_counts=`{'CPU': 0, 'GPU': 1}`, admission_targets=`{'CPU': 0, 'GPU': 1}`
- `policy_fallback` acceptable=`true`, events=`1`, files_refreshed=`128`, total_ms=`3.042`, throughput_files_s=`42074.8`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 1, 'GPU': 0}`

## Scope
This artifact supports only a mounted open-file envelope-refresh workflow. It does not prove hardware-backed credential release, persistent PCR binding, or foreground QoS recovery.

## Methodology Metadata

- Run count meets headline minimum: `false`
- Full workload warmup retained: `true`
- CPU governor ready: `false`
- Thermal log nonempty: `true`
