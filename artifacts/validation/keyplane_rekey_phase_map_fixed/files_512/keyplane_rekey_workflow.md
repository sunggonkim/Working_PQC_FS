# Key-Plane Rekey Workflow

- Overall pass: `true`
- Files per mode: `512`
- GPU-vs-CPU speedup: `1.680`
- Measured repetitions: `3`
- Warmup runs: `1`

## Mode Summaries
- `cpu_only` runs=`3`, acceptable_runs=`3`, median_total_ms=`11.330`, ci95_total_ms=`[11.322, 11.393]`, median_throughput_files_s=`45188.2`
- `gpu_batch` runs=`3`, acceptable_runs=`3`, median_total_ms=`6.782`, ci95_total_ms=`[6.453, 7.141]`, median_throughput_files_s=`75490.6`
- `policy_fallback` runs=`3`, acceptable_runs=`3`, median_total_ms=`11.432`, ci95_total_ms=`[11.345, 11.438]`, median_throughput_files_s=`44786.2`

## Representative Modes
- `cpu_only` acceptable=`true`, events=`1`, files_refreshed=`512`, total_ms=`11.330`, throughput_files_s=`45188.2`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`
- `gpu_batch` acceptable=`true`, events=`1`, files_refreshed=`512`, total_ms=`7.141`, throughput_files_s=`71698.6`, run_counts=`{'CPU': 0, 'GPU': 1}`, admission_targets=`{'CPU': 0, 'GPU': 1}`
- `policy_fallback` acceptable=`true`, events=`1`, files_refreshed=`512`, total_ms=`11.345`, throughput_files_s=`45128.0`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 1, 'GPU': 0}`

## Scope
This artifact supports only a mounted open-file envelope-refresh workflow. It does not prove hardware-backed credential release, persistent PCR binding, or foreground QoS recovery.

## Methodology Metadata

- Run count meets headline minimum: `false`
- Full workload warmup retained: `true`
- CPU governor ready: `false`
- Thermal log nonempty: `true`
