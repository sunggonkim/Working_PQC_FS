# Edge Baseline Matrix

- Overall pass: `true`
- Modes: `plaintext, gocryptfs, dmcrypt, aegisq`

## Throughput (MiB/s)

| Workload | plaintext | gocryptfs | dmcrypt | aegisq |
| --- | ---: | ---: | ---: | ---: |
| `gstreamer_multimedia_frame_ingest` | 15.58 | 13.35 | 15.33 | 7.43 |
| `ffmpeg_svt_av1_video_encode` | 0.28 | 0.27 | 0.27 | 0.27 |
| `opencv_frame_archive` | 42.91 | 38.41 | 9.66 | 17.69 |
| `mcap_sensor_bag` | 97.40 | 85.10 | 13.88 | 80.36 |
| `feature_vector_spill` | 356.12 | 235.76 | 11.51 | 160.06 |

## Latency (p99 fsync if available, otherwise workload wall time; ms)

| Workload | plaintext | gocryptfs | dmcrypt | aegisq |
| --- | ---: | ---: | ---: | ---: |
| `gstreamer_multimedia_frame_ingest` | 78.76 | 91.87 | 80.04 | 165.12 |
| `ffmpeg_svt_av1_video_encode` | 899.75 | 923.70 | 903.50 | 906.29 |
| `opencv_frame_archive` | 0.91 | 2.07 | 12.93 | 112.55 |
| `mcap_sensor_bag` | 45.13 | 51.65 | 316.79 | 54.70 |
| `feature_vector_spill` | 1.62 | 3.62 | 543.11 | 5.78 |
