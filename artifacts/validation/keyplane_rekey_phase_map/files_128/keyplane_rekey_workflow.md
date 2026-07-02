# Key-Plane Rekey Workflow

- Overall pass: `false`
- Files per mode: `128`
- GPU-vs-CPU speedup: `0.994`
- Measured repetitions: `3`
- Warmup runs: `1`

## Mode Summaries
- `cpu_only` runs=`3`, acceptable_runs=`3`, median_total_ms=`3.348`, ci95_total_ms=`[3.288, 3.349]`, median_throughput_files_s=`38236.3`
- `gpu_batch` runs=`3`, acceptable_runs=`0`, median_total_ms=`3.350`, ci95_total_ms=`[3.327, 3.371]`, median_throughput_files_s=`38206.7`
- `policy_fallback` runs=`3`, acceptable_runs=`0`, median_total_ms=`3.281`, ci95_total_ms=`[3.261, 3.369]`, median_throughput_files_s=`39007.7`

## Representative Modes
- `cpu_only` acceptable=`true`, events=`64`, files_refreshed=`128`, total_ms=`3.348`, throughput_files_s=`38236.3`, run_counts=`{'CPU': 64, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`
- `gpu_batch` acceptable=`false`, events=`64`, files_refreshed=`128`, total_ms=`3.327`, throughput_files_s=`38470.8`, run_counts=`{'CPU': 64, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`
- `policy_fallback` acceptable=`false`, events=`64`, files_refreshed=`128`, total_ms=`3.261`, throughput_files_s=`39249.4`, run_counts=`{'CPU': 64, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`

## Scope
This artifact supports only a mounted open-file envelope-refresh workflow. It does not prove hardware-backed credential release, persistent PCR binding, or foreground QoS recovery.

## Methodology Metadata

- Run count meets headline minimum: `false`
- Full workload warmup retained: `true`
- CPU governor ready: `false`
- Thermal log nonempty: `true`
