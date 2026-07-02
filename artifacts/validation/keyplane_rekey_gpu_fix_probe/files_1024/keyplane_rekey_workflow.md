# Key-Plane Rekey Workflow

- Overall pass: `false`
- Files per mode: `1024`
- GPU-vs-CPU speedup: `0.162`
- Measured repetitions: `1`
- Warmup runs: `0`

## Mode Summaries
- `cpu_only` runs=`1`, acceptable_runs=`1`, median_total_ms=`23.488`, ci95_total_ms=`[23.488, 23.488]`, median_throughput_files_s=`43597.1`
- `gpu_batch` runs=`1`, acceptable_runs=`0`, median_total_ms=`145.272`, ci95_total_ms=`[145.272, 145.272]`, median_throughput_files_s=`7048.8`
- `policy_fallback` runs=`1`, acceptable_runs=`1`, median_total_ms=`22.545`, ci95_total_ms=`[22.545, 22.545]`, median_throughput_files_s=`45420.3`

## Representative Modes
- `cpu_only` acceptable=`true`, events=`1`, files_refreshed=`1024`, total_ms=`23.488`, throughput_files_s=`43597.1`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`
- `gpu_batch` acceptable=`false`, events=`1`, files_refreshed=`1024`, total_ms=`145.272`, throughput_files_s=`7048.8`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 1}`
- `policy_fallback` acceptable=`true`, events=`1`, files_refreshed=`1024`, total_ms=`22.545`, throughput_files_s=`45420.3`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 1, 'GPU': 0}`

## Scope
This artifact supports only a mounted open-file envelope-refresh workflow. It does not prove hardware-backed credential release, persistent PCR binding, or foreground QoS recovery.

## Methodology Metadata

- Run count meets headline minimum: `false`
- Full workload warmup retained: `false`
- CPU governor ready: `false`
- Thermal log nonempty: `true`
