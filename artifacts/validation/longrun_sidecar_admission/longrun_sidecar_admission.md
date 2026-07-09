# Long-run Sidecar and Admission Probe

- Overall pass: `true`
- Timestamp: `2026-07-02T23:44:28.245383+00:00`

## Sidecar Growth

- Same-block overwrites: `512`
- Block size: `4096` bytes
- Data sidecar growth per overwrite: `4096.0` bytes
- Journal sidecar growth per overwrite: `192.0` bytes
- Data+journal growth per overwrite: `4288.0` bytes
- Median overwrite+fsync latency: `1.332` ms
- p99 overwrite+fsync latency: `1.754` ms
- Data+journal reclaimed after unlink: `100.00`%

## Admission Long-run

- Samples: `512`
- Expected targets: `{'CPU': 469, 'GPU': 43}`
- Actual targets: `{'CPU': 469, 'GPU': 43}`
- False positives: `0`
- False negatives: `0`
- Reason mismatches: `0`

## Scope

- This is a mounted overwrite/reclaim stress row and admission-interface long-run row.
- It is not fscrypt evidence, not online compaction, and not physical power-loss evidence.
