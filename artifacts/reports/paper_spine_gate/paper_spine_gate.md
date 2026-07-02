# Paper spine gate

- Overall pass: `True`
- Page count: `14`
- Figure source: `artifacts/results/paper_spine_gate/first_page_frozen_baseline_data.json`

## First-page figure data

| Row | Throughput MiB/s | p99 ms | Pass |
| --- | ---: | ---: | ---: |
| Plaintext | 30.238 | 0.079 | `True` |
| gocryptfs | 21.712 | 0.061 | `True` |
| dm-crypt | 9.948 | 0.264 | `True` |
| AEGIS-Q strict | 18.144 | 0.027 | `True` |

## Gate checks

- First-page Figure 1 present: `True`
- First-page Figure 1 values present: `True`
- First-page Table 1 present: `True`
- Required Table 1 terms present: `True`
- Positive-before-defensive ordering: `True`

## Contribution map

| Contribution | Intro map | Design | Evaluation | Mapped |
| --- | ---: | ---: | ---: | ---: |
| C1 Placement-safe storage format | `True` | `True` | `True` | `True` |
| C2 CPU data lane, GPU/PQC maintenance lane | `True` | `True` | `True` | `True` |
| C3 Recovery and replay boundary | `True` | `True` | `True` | `True` |
| C4 Storage-visible QoS control | `True` | `True` | `True` | `True` |
