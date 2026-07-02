# Edge Data-Intensive Suite

- Overall pass: `true`

| Workload | Category | Files | MiB | p99 ms | MiB/s |
| --- | --- | ---: | ---: | ---: | ---: |
| `gstreamer_multimedia_frame_ingest` | video/multimedia ingest | 48 | 1.23 | 163.25 | 7.52 |
| `ffmpeg_svt_av1_video_encode` | video encode/stream archive | 1 | 0.25 | 888.36 | 0.28 |
| `opencv_frame_archive` | vision preprocessing/frame archive | 48 | 6.27 | 112.09 | 17.03 |
| `mcap_sensor_bag` | robotics/autoware-style sensor bag | 1 | 4.40 | 54.09 | 81.26 |
| `feature_vector_spill` | AI feature/vector spill | 24 | 24.00 | 29.40 | 139.23 |
