# Edge Data-Intensive Suite

- Overall pass: `true`

| Workload | Category | Files | MiB | p99 ms | MiB/s |
| --- | --- | ---: | ---: | ---: | ---: |
| `gstreamer_multimedia_frame_ingest` | video/multimedia ingest | 8 | 0.20 | 189.65 | 1.08 |
| `ffmpeg_svt_av1_video_encode` | video encode/stream archive | 1 | 0.03 | 401.40 | 0.08 |
| `opencv_frame_archive` | vision preprocessing/frame archive | 8 | 1.05 | 147.30 | 4.98 |
| `mcap_sensor_bag` | robotics/autoware-style sensor bag | 1 | 0.09 | 4.02 | 23.42 |
| `feature_vector_spill` | AI feature/vector spill | 4 | 0.50 | 2.73 | 48.30 |
