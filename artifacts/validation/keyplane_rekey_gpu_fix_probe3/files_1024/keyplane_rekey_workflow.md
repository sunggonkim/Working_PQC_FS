# Key-Plane Rekey Workflow

- Overall pass: `false`
- Files per mode: `1024`
- GPU-vs-CPU speedup: `0.179`
- Measured repetitions: `1`
- Warmup runs: `0`

## Mode Summaries
- `cpu_only` runs=`1`, acceptable_runs=`1`, median_total_ms=`22.625`, ci95_total_ms=`[22.625, 22.625]`, median_throughput_files_s=`45259.9`
- `gpu_batch` runs=`1`, acceptable_runs=`1`, median_total_ms=`126.366`, ci95_total_ms=`[126.366, 126.366]`, median_throughput_files_s=`8103.5`
- `policy_fallback` runs=`1`, acceptable_runs=`1`, median_total_ms=`22.309`, ci95_total_ms=`[22.309, 22.309]`, median_throughput_files_s=`45901.4`

## Representative Modes
- `cpu_only` acceptable=`true`, events=`1`, files_refreshed=`1024`, total_ms=`22.625`, throughput_files_s=`45259.9`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`
- `gpu_batch` acceptable=`true`, events=`1`, files_refreshed=`1024`, total_ms=`126.366`, throughput_files_s=`8103.5`, run_counts=`{'CPU': 0, 'GPU': 1}`, admission_targets=`{'CPU': 0, 'GPU': 1}`
- `policy_fallback` acceptable=`true`, events=`1`, files_refreshed=`1024`, total_ms=`22.309`, throughput_files_s=`45901.4`, run_counts=`{'CPU': 1, 'GPU': 0}`, admission_targets=`{'CPU': 1, 'GPU': 0}`

## Scope
This artifact supports only a mounted open-file envelope-refresh workflow. It does not prove hardware-backed credential release, persistent PCR binding, or foreground QoS recovery.

## Methodology Metadata

- Run count meets headline minimum: `false`
- Full workload warmup retained: `false`
- CPU governor ready: `false`
- Thermal log nonempty: `true`
