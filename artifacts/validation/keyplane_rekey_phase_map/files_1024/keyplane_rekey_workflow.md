# Key-Plane Rekey Workflow

- Overall pass: `false`
- Files per mode: `1024`
- GPU-vs-CPU speedup: `0.999`
- Measured repetitions: `3`
- Warmup runs: `1`

## Mode Summaries
- `cpu_only` runs=`3`, acceptable_runs=`3`, median_total_ms=`25.254`, ci95_total_ms=`[24.835, 26.208]`, median_throughput_files_s=`40548.2`
- `gpu_batch` runs=`3`, acceptable_runs=`0`, median_total_ms=`25.400`, ci95_total_ms=`[24.866, 245.006]`, median_throughput_files_s=`40315.1`
- `policy_fallback` runs=`3`, acceptable_runs=`0`, median_total_ms=`25.699`, ci95_total_ms=`[25.197, 25.950]`, median_throughput_files_s=`39846.5`

## Representative Modes
- `cpu_only` acceptable=`true`, events=`512`, files_refreshed=`1024`, total_ms=`24.835`, throughput_files_s=`41232.6`, run_counts=`{'CPU': 512, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`
- `gpu_batch` acceptable=`false`, events=`512`, files_refreshed=`1024`, total_ms=`24.866`, throughput_files_s=`41181.6`, run_counts=`{'CPU': 512, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`
- `policy_fallback` acceptable=`false`, events=`512`, files_refreshed=`1024`, total_ms=`25.699`, throughput_files_s=`39846.5`, run_counts=`{'CPU': 512, 'GPU': 0}`, admission_targets=`{'CPU': 0, 'GPU': 0}`

## Scope
This artifact supports only a mounted open-file envelope-refresh workflow. It does not prove hardware-backed credential release, persistent PCR binding, or foreground QoS recovery.

## Methodology Metadata

- Run count meets headline minimum: `false`
- Full workload warmup retained: `true`
- CPU governor ready: `false`
- Thermal log nonempty: `true`
