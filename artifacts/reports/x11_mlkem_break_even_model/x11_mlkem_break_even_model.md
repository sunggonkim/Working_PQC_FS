# X11 ML-KEM/cuPQC break-even closeout

Overall pass: `True`

## Verdict

X11 is closed: cuPQC is not oversold as ordinary-write acceleration; the retained data show a primitive GPU crossover at batch 16, a 2.51x mounted 1024-file workflow gain under slack, CPU-equivalent fallback without slack, and a phase-map where 128 files remain CPU-favored while 512+ files benefit from the warmed GPU lane.

## Mounted workflow

- CPU median: `22.478` ms
- GPU-with-slack median: `8.939` ms
- Policy fallback median: `22.586` ms
- Speedup median: `2.514x`

## Modeled break-even

- Base range: `107`--`276` files
- +5 ms pressure range: `0.45`--`0.55`K files

## Checks

- `ml_kem_keygen_required_batches_present`: `True`
- `ml_kem_encaps_required_batches_present`: `True`
- `ml_kem_decaps_required_batches_present`: `True`
- `ml_kem_keygen_batch1_cpu_wins`: `True`
- `ml_kem_encaps_batch1_cpu_wins`: `True`
- `ml_kem_decaps_batch1_cpu_wins`: `True`
- `ml_kem_keygen_batch16_gpu_wins`: `True`
- `ml_kem_encaps_batch16_gpu_wins`: `True`
- `ml_kem_decaps_batch16_gpu_wins`: `True`
- `workflow_batch_1024`: `True`
- `phase_map_runs_3`: `True`
- `workflow_speedup_positive`: `True`
- `fallback_cpu_equivalent`: `True`
- `modes_all_acceptable`: `True`
- `base_break_even_below_1024`: `True`
- `paper_complete`: `True`
- `checklist_complete`: `True`

## Residual risk

This is a retained-data model on one Jetson-class UMA platform, not a cross-platform portability proof or a claim that ML-KEM accelerates bulk file writes.
