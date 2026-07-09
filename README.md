# AEGIS-Q

AEGIS-Q is a UMA-aware secure edge file-encryption runtime for Jetson-class
accelerated edge devices.  The current paper direction is:

```text
EDGE_FILE_ENCRYPTION_CPU_GPU_UMA_RUNTIME
```

The paper is intentionally scoped as an edge secure file-encryption runtime,
not as a full filesystem-conformance, physical power-loss-certification, or
cross-SoC portability paper.

## Current Paper State

- Paper source: `Paper/main.tex` plus `Paper/*.tex`
- Built paper: `Paper/main.pdf`
- Current length: 14 pages
- Live review checklist: `SUBMISSION_CHECKLIST.md`
- Current review closeout audit:
  `artifacts/reports/review_acceptance_structure_audit/review_acceptance_structure_audit.md`

The current claim is narrow and deliberate:

- AES-GCM authenticated file publication stays on the CPU data path.
- ML-KEM/cuPQC is an elastic key-plane maintenance lane for independent,
  batched, slack-tolerant rekey/envelope-refresh work.
- CUDA managed memory is executor-local locality and ordering machinery, not a
  storage-DMA, GPUDirect, RDMA, or direct NVMe-to-UVM claim.
- The mounted runtime exposes storage-visible QoS, scoped remount/replay
  checks, and fail-closed placement decisions for Jetson-style edge workloads.
- Baseline comparisons are mode-aligned rows for plaintext/lowerfs, gocryptfs,
  dm-crypt, and AEGIS-Q.  fscrypt is documented as unavailable on the measured
  host and is not reported as a measured throughput row.

## Non-Claims

Do not expand the paper into these claims without new evidence and an explicit
scope change:

- Full POSIX filesystem replacement.
- Shared encrypted-file `mmap`/`msync`, arbitrary byte-range transactions, or
  broad application concurrency.
- Physical power-loss, kernel-crash, reboot, device-cache, or arbitrary lower
  filesystem xattr certification.
- Persistent PCR-bound freshness, sealed mount-key release, comprehensive
  rollback resistance, or deployed TPM NV lifecycle management.
- Cross-SoC portability beyond the tested Jetson-class CUDA/TPM stack.
- Foreground non-storage AI QoS recovery.  TensorRT/YOLO rows are physical
  co-run/interference evidence, not a claim that AEGIS-Q restores foreground
  inference p99.
- GPU isolation, side-channel resistance, constant-time GPU execution, or
  IOMMU/PASID/SVA safety proof.

## Review-Handling Status

The latest review is handled by tightening the claim, adding targeted evidence,
and moving unsupported demands into explicit non-claims.  The response is not
"this guarantees acceptance"; it is "the repeated review no longer contradicts
the scoped paper claim."

| Review concern | Current paper response |
| --- | --- |
| Lower-filesystem/power-loss assumptions | P1--P3 are stated as preconditions.  The paper reports daemon cutpoints, D/J/C matrices, remount oracles, and lower-block interruption, not physical power-loss certification. |
| Narrow GPU/PQC maintenance lane | The workflow is framed as batched edge lifecycle maintenance: group rotation, credential rollover, and incident-response rewraps. |
| GPU usefulness vs CPU data path | AES-GCM data stays CPU-first; GPU/cuPQC is admitted only for large independent ML-KEM batches with slack and fresh telemetry. |
| Multi-writer and RSS gaps | Evaluation reports writer scaling, RSS/CPU, sidecar bytes, and root causes: FUSE crossings, per-file publication serialization, append-only sidecars/journals, and checkpoint metadata. |
| fscrypt missing | fscrypt is not plotted; the host/kernel limitation is documented and no fscrypt speedup is claimed. |
| Warm-cache p99 artifact risk | The frozen fio method is stated: fio 3.36, 4 KiB random 70/30, buffered I/O, per-operation `fdatasync`, qd=1, one job, one warmup, five measured reps, p99=max retained read/write clat percentile. |
| SQLite-only QoS concern | The evaluation connects SQLite QoS to streaming/logging/vector rows, app-state rows, TensorRT/YOLO co-run, and controller sensitivity. |
| Stale/malicious telemetry | Telemetry is not a trusted security input.  Spoofing can cause DoS/progress loss or worse foreground tail latency, but cannot expose plaintext or bypass publication. |
| Accelerator DMA/IOMMU risk | The paper states no lowerfs page registration with GPU, no GPUDirect/RDMA storage path, no SVA/PASID security reliance, and compromised kernel/driver/IOMMU paths out of scope. |
| Space amplification/GC | Sidecar bytes and daemon RSS are reported; overwritten records may remain until unlink/truncate; online data-sidecar GC is not claimed. |

## Artifact Layout

Artifacts are retained evidence, not the paper argument.  The paper should make
its claims directly through figures, captions, and text.  Use artifacts only to
audit or regenerate those claims.

### `artifacts/reports/`

Small generated audit reports that check paper structure, claim boundaries, and
review response consistency.

Important reports:

- `review_acceptance_structure_audit/`: latest review-to-paper structure audit.
- `recurring_review_elimination/`: recurring-review theme closeout.
- `paper_spine_gate/`: first-page and thesis-spine gate.
- `figure_table_obligations/`: figure/table coverage and layout obligations.
- `evaluation_completeness_matrix/`: evaluation labels mapped to required rows.
- `final_claim_evidence_manifest/`: numeric and cross-claim evidence mapping.
- `design_eval_isomorphism/`: design mechanism to evaluation-row alignment.
- `related_work_applicability/`: related-work and competitor-boundary audit.
- `dangerous_claim_lint/`: catches unsupported broad claims.

### `artifacts/validation/`

Retained validation bundles and raw-ish structured outputs for measured rows.
These are the evidence sources behind the figures and tables.

Current high-value validation groups:

- `frozen_aegisq_strict_contract/` and `frozen_aegisq_contract/`: frozen fio
  contract rows and repetitions.
- `frozen_aegisq_ablation_none/`, `frozen_aegisq_ablation_data/`, and
  `frozen_aegisq_ablation_data-journal/`: sync/publication ablation inputs.
- `edge_baseline_matrix/`: plaintext, gocryptfs, dm-crypt, and AEGIS-Q rows for
  the Jetson data-intensive workload comparison.
- `edge_data_intensive_suite/`, `edge_opencv_latency_480/`: GStreamer,
  FFmpeg/SVT-AV1, OpenCV, MCAP, and vector-spill workload rows.
- `io_resource_matrix/`: read-ratio sweep, writer scaling, daemon CPU/RSS.
- `resource_contention_closeout/`: telemetry overhead, sidecar footprint, and
  post-remount read contention rows.
- `keyplane_rekey_phase_map_fixed/`: mounted ML-KEM refresh phase map and
  slack/no-slack placement behavior.
- `tensorrt_yolo_physical/`: physical TensorRT/YOLO co-run pressure row.
- `kernel_baseline_feasibility/`: fscrypt environment verdict.
- `publication_protocol_fault_matrix/`, `generation_fault_matrix/`,
  `sqlite_recovery_oracle/`: selected recovery/replay/fault evidence.
- `qos_sqlite_hero_bundle/`, `sqlite_mode_matrix/`, and
  `qos_sensitivity_analysis/`: SQLite QoS, WAL/DELETE durability-mode breadth,
  and controller sensitivity data.

### `artifacts/results/` and `artifacts/probes/`

Historical motivation, probe, and baseline material.  These can provide context
but should not override the live paper, checklist, or latest audit reports.

Large local disk images such as `*.img` are ignored by `.gitignore` and should
not be committed.  The retained Git artifacts are small structured summaries,
figures, logs, and CSV/JSON/MD evidence.

## Figures

Paper figures live under `Paper/Figures/`.  The current paper uses one-column
figures with subfigures where needed instead of large table-heavy summaries.
Key generated figure families:

- `fig_first_page_qos.*`: first-page frozen-contract baseline signal.
- `fig_sync_ablation*`: authenticated-publication sync cost.
- `fig_eval_summary_*`: key-plane, mounted QoS, and frozen baseline summary.
- `fig_gap_workload_*`: Jetson edge workload throughput/latency comparison.
- `fig_io_resource_*`: read-heavy, writer-scaling, and resource footprint rows.
- `fig_resource_*`: telemetry overhead, sidecar/RSS, and read contention.
- `fig_verified_microbench_*`: CPU/GPU AES-GCM and ML-KEM placement evidence.
- `fig_detail_*`: recovery oracle, QoS sensitivity, and elastic admission.

## Verification

For paper readiness:

```bash
(cd Paper && \
  pdflatex -interaction=nonstopmode main.tex && \
  bibtex main && \
  pdflatex -interaction=nonstopmode main.tex && \
  pdflatex -interaction=nonstopmode main.tex)

pdfinfo Paper/main.pdf | rg '^(Title|Pages):'
rg -n "Overfull|undefined|Undefined|Citation.*undefined|Reference.*undefined|Rerun" Paper/main.log
```

Expected current result:

- `Pages: 14`
- no undefined citation/reference hits
- no `Overfull` hits
- the only `Rerun` hit should be the package banner from `rerunfilecheck`

For review/audit readiness:

```bash
python3 code/experiments/build_review_acceptance_structure_audit.py
python3 code/experiments/build_recurring_review_elimination_audit.py
python3 code/experiments/build_paper_spine_gate.py
python3 code/experiments/build_figure_table_obligation_audit.py
python3 code/experiments/build_evaluation_completeness_matrix.py
python3 code/experiments/build_final_claim_evidence_manifest.py
python3 code/experiments/build_design_eval_isomorphism_audit.py
python3 code/experiments/build_cross_section_alignment_audit.py
python3 code/experiments/build_related_work_applicability_audit.py
git diff --check --
```

Expected current result:

- `review_acceptance_structure_audit`: `gates_ok: true`,
  `highest_remaining_review_risks: []`, and current-structure score `16/16`.
- other listed audits: `overall_pass: true`, `pages: 14`, `violations: 0`
  where applicable.

## Artifact Discipline

Do not create or commit new artifacts by default.  Add a retained artifact only
when it closes a named repeated reviewer objection or is required to regenerate
the paper figures.

Good changes:

- Small paper edits that make the edge-runtime spine clearer.
- Narrow script updates when a guard is stale.
- Replots that replace a figure used by `Paper/main.pdf`.
- Validation bundles tied to a figure, table, or explicit reviewer objection.

Bad changes:

- Broad artifact sweeps with no paper claim change.
- New physical power-loss, kernel-crash, drive-cache, cross-platform, or full
  POSIX campaigns unless the paper scope changes.
- New foreground non-storage AI QoS traces unless that claim is deliberately
  reopened.
- Raw disk images, models, TensorRT plans, build trees, mount directories, or
  temporary logs.

## Code Ownership

Production code and experiments live under `code/`; see `code/README.md` for
module boundaries, CMake ownership, and experiment placement rules.
