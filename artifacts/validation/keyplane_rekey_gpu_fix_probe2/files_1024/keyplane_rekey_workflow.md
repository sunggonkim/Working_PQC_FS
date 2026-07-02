# Key-Plane Rekey Workflow

- Overall pass: `false`
- Files per mode: `1024`
- GPU-vs-CPU speedup: `0.162`
- Measured repetitions: `1`
- Warmup runs: `0`

## Mode Summaries
- `cpu_only` runs=`1`, acceptable_runs=`1`, median_total_ms=`22.417`, ci95_total_ms=`[22.417, 22.417]`, median_throughput_files_s=`45680.4`
- `gpu_batch` runs=`1`, acceptable_runs=`0`, median_total_ms=`138.118`, ci95_total_ms=`[138.118, 138.118]`, median_throughput_files_s=`7413.9`
- `policy_fallback` runs=`1`, acceptable_runs=`1`, median_total_ms=`22.443`, ci95_total_ms=`[22.443, 22.443]`, median_throughput_files_s=`45626.9`

## Representative Modes
- `cpu_only` acceptable=`true`, events=`1`, files_refreshed=`1024`, total_ms=`22.417`, throughput_files_s=`45680.4`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`
- `gpu_batch` acceptable=`false`, events=`1`, files_refreshed=`1024`, total_ms=`138.118`, throughput_files_s=`7413.9`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 1}`
- `policy_fallback` acceptable=`true`, events=`1`, files_refreshed=`1024`, total_ms=`22.443`, throughput_files_s=`45626.9`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 1, 'GPU': 0}`

## Scope
This artifact supports only a mounted open-file envelope-refresh workflow. It does not prove hardware-backed credential release, persistent PCR binding, or foreground QoS recovery.

## Methodology Metadata

- Run count meets headline minimum: `false`
- Full workload warmup retained: `false`
- CPU governor ready: `false`
- Thermal log nonempty: `true`
