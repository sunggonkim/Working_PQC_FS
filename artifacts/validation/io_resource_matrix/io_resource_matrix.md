# I/O Resource Matrix

- Overall pass: `true`
- Modes: `plaintext, gocryptfs, aegisq`
- Read ratios: `[50, 70, 90, 100]`
- Writer clients: `[1, 2, 4]`

## Read-Ratio Throughput (MiB/s)

| Read % | Plaintext | gocryptfs | AEGIS-Q |
| ---: | ---: | ---: | ---: |
| 50 | 32.50 | 17.42 | 11.50 |
| 70 | 34.15 | 22.38 | 17.67 |
| 90 | 36.00 | 31.33 | 38.60 |
| 100 | 89.67 | 202.69 | 196.37 |

## Writer Scaling Throughput (MiB/s)

| Clients | Plaintext | gocryptfs | AEGIS-Q |
| ---: | ---: | ---: | ---: |
| 1 | 29.61 | 11.79 | 5.98 |
| 2 | 40.57 | 15.44 | 7.65 |
| 4 | 43.96 | 30.07 | 13.04 |

## Resource Summary at 70/30

| Mode | Daemon CPU % of one core | Daemon RSS peak MiB | fio CPU % |
| --- | ---: | ---: | ---: |
| plaintext | n/a | n/a | 4.47 |
| gocryptfs | 16.96 | 55.41 | 5.25 |
| aegisq | 14.69 | 117.73 | 2.72 |
