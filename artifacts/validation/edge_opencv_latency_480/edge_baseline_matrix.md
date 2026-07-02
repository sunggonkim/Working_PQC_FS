# Edge Baseline Matrix

- Overall pass: `true`
- Modes: `plaintext, gocryptfs, dmcrypt, aegisq`

## Throughput (MiB/s)

| Workload | plaintext | gocryptfs | dmcrypt | aegisq |
| --- | ---: | ---: | ---: | ---: |
| `opencv_frame_archive` | 43.09 | 39.72 | 9.06 | 23.99 |

## Latency (p99 fsync if available, otherwise workload wall time; ms)

| Workload | plaintext | gocryptfs | dmcrypt | aegisq |
| --- | ---: | ---: | ---: | ---: |
| `opencv_frame_archive` | 0.72 | 1.24 | 12.13 | 3.59 |
