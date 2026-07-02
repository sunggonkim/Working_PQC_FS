# TensorRT/YOLO CI report

This report is derived from per-trial TensorRT/YOLO physical co-run measurements.

- bootstrap trials: 1000
- statistic: median
- confidence level: 95%

## yolov8:adaptive
- engine: /home/thor/skim/pqc_encrpyted_fs/artifacts/models/yolov8n.plan
- duration_s: 5.0
- trials: 3
- pooled sample count: 8885
- median of trial medians: 0.841103 ms (95% CI 0.836513--0.841921)
- pooled median: 0.840509 ms
- trial summaries:
  - trial 0: median 0.841921 ms (95% CI 0.841333--0.842639), p95 2.767979 ms, p99 2.851836 ms, n=2964
  - trial 1: median 0.836513 ms (95% CI 0.835732--0.837278), p95 2.761706 ms, p99 2.835583 ms, n=2960
  - trial 2: median 0.841103 ms (95% CI 0.840510--0.841879), p95 2.775741 ms, p99 2.844946 ms, n=2961

## yolov8:cpu_only
- engine: /home/thor/skim/pqc_encrpyted_fs/artifacts/models/yolov8n.plan
- duration_s: 5.0
- trials: 3
- pooled sample count: 11683
- median of trial medians: 0.835417 ms (95% CI 0.834898--0.842278)
- pooled median: 0.837314 ms
- trial summaries:
  - trial 0: median 0.835417 ms (95% CI 0.835138--0.835713), p95 0.898662 ms, p99 0.915326 ms, n=3907
  - trial 1: median 0.834898 ms (95% CI 0.834620--0.835130), p95 0.896093 ms, p99 0.912308 ms, n=3883
  - trial 2: median 0.842278 ms (95% CI 0.841944--0.842693), p95 0.904324 ms, p99 0.922367 ms, n=3893

## yolov8:gpu_only
- engine: /home/thor/skim/pqc_encrpyted_fs/artifacts/models/yolov8n.plan
- duration_s: 5.0
- trials: 3
- pooled sample count: 5633
- median of trial medians: 0.966736 ms (95% CI 0.934537--0.970269)
- pooled median: 0.953658 ms
- trial summaries:
  - trial 0: median 0.934537 ms (95% CI 0.927713--0.944037), p95 4.844035 ms, p99 5.404368 ms, n=1893
  - trial 1: median 0.970269 ms (95% CI 0.952889--0.990801), p95 4.861936 ms, p99 5.431833 ms, n=1874
  - trial 2: median 0.966736 ms (95% CI 0.948029--0.984370), p95 4.820160 ms, p99 5.420399 ms, n=1866

## yolov8:inference_only
- engine: /home/thor/skim/pqc_encrpyted_fs/artifacts/models/yolov8n.plan
- duration_s: 5.0
- trials: 3
- pooled sample count: 11919
- median of trial medians: 0.833917 ms (95% CI 0.827556--0.835194)
- pooled median: 0.832741 ms
- trial summaries:
  - trial 0: median 0.827556 ms (95% CI 0.827352--0.827741), p95 0.893814 ms, p99 0.909127 ms, n=4006
  - trial 1: median 0.835194 ms (95% CI 0.834940--0.835412), p95 0.901325 ms, p99 0.915489 ms, n=3956
  - trial 2: median 0.833917 ms (95% CI 0.833676--0.834204), p95 0.898111 ms, p99 0.912519 ms, n=3957
