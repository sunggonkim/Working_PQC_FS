# Key-Plane Rekey Workflow

- Overall pass: `true`
- Files per mode: `1024`
- GPU-vs-CPU speedup: `2.514`
- Measured repetitions: `3`
- Warmup runs: `1`

## Mode Summaries
- `cpu_only` runs=`3`, acceptable_runs=`3`, median_total_ms=`22.478`, ci95_total_ms=`[22.471, 22.539]`, median_throughput_files_s=`45555.7`
- `gpu_batch` runs=`3`, acceptable_runs=`3`, median_total_ms=`8.939`, ci95_total_ms=`[8.932, 9.585]`, median_throughput_files_s=`114555.5`
- `policy_fallback` runs=`3`, acceptable_runs=`3`, median_total_ms=`22.586`, ci95_total_ms=`[22.539, 22.658]`, median_throughput_files_s=`45337.8`

## Representative Modes
- `cpu_only` acceptable=`true`, events=`1`, files_refreshed=`1024`, total_ms=`22.471`, throughput_files_s=`45568.8`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`
- `gpu_batch` acceptable=`true`, events=`1`, files_refreshed=`1024`, total_ms=`8.939`, throughput_files_s=`114555.5`, run_counts=`{'CPU': 0, 'GPU': 1}`, admission_targets=`{'CPU': 0, 'GPU': 1}`
- `policy_fallback` acceptable=`true`, events=`1`, files_refreshed=`1024`, total_ms=`22.539`, throughput_files_s=`45432.8`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 1, 'GPU': 0}`

## Scope
This artifact supports only a mounted open-file envelope-refresh workflow. It does not prove hardware-backed credential release, persistent PCR binding, or foreground QoS recovery.

## Methodology Metadata

- Run count meets headline minimum: `false`
- Full workload warmup retained: `true`
- CPU governor ready: `false`
- Thermal log nonempty: `true`
