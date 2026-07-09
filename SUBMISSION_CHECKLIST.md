# SUBMISSION_CHECKLIST

This is the only live checklist for AEGIS-Q.  Keep it short: closed work is
summarized only when it prevents a repeated review objection from returning.

## Direction Lock

`EDGE_FILE_ENCRYPTION_CPU_GPU_UMA_RUNTIME`

AEGIS-Q is an edge secure file-encryption runtime for Jetson-class UMA SoCs,
not a general filesystem-conformance, power-loss-certification, or portability
paper.

Core thesis:

- Problem spine: Jetson-class edge devices keep long-lived camera/database/log/
  model-cache/vector-spill files locally; existing encryption layers protect
  bytes but do not jointly see file publication state, UMA pressure,
  accelerator slack, and foreground QoS.  AEGIS-Q exists to solve this mounted
  edge-runtime placement/publication problem, not to compete as a full POSIX
  filesystem.
- Foreground file publication is CPU-first AES-GCM plus
  data/journal/checkpoint ordering.
- GPU/cuPQC is an elastic key-plane maintenance lane for independent, batched,
  slack-tolerant ML-KEM work.
- CUDA managed memory is executor-local locality/order machinery, not storage
  DMA, GPUDirect, or NVMe-to-UVM correctness.
- The mounted runtime combines authenticated publication, storage-visible QoS,
  scoped recovery/replay checks, and fail-closed placement decisions.
- Write claims as operational guarantees, not internal artifact language:
  avoid legacy wiring terminology; say measured telemetry reaches the mounted
  throttle path that controls elastic writes.
- Keep baseline durability contract-aligned: plaintext is lowerfs fsync,
  gocryptfs is user-space encrypted-file fsync, dm-crypt is ext4/block fsync,
  AEGIS-Q strict is data-before-journal-before-checkpoint publication, and
  epoch/default rows are ablations rather than the frozen baseline.

Use `Paper/Previous paper` only as a structure template: pressure, failed naive
approaches, core insight, concrete mechanisms, and evaluation questions that
close exactly those claims.

Previous-paper writing lock:

- Write the paper like the accepted prior papers: problem pressure first, failed
  naive approaches second, one design insight third, then figure-indexed
  mechanisms and graph-indexed evaluation.
- Keep the submission anonymized unless the venue phase explicitly requires
  camera-ready metadata: no real author names, emails, affiliations, or
  author-named editing macros in `Paper/main.tex`.
- Use `Paper/Previous paper` as the standing style reference for section shape,
  dense graph placement, and `\noindent\textbf{...}` topic blocks inside a
  subsection instead of drifting into long unlabeled paragraphs.
- Do not let reviewer-defense vocabulary drive the main text.  Words such as
  claim, boundary, evidence, contract, artifact, and audit should be rare in
  Introduction/Background/Design/Evaluation; use them mainly in Security,
  Discussion, or checklist logic.
- Expand local terminology before abbreviating it.  Use
  `data/journal/checkpoint (D/J/C)` on first use in reader-facing sections and
  avoid making `D/J/C` or `claim boundary` carry the argument by itself.
- Each paragraph should do one job: motivate a pressure, name a mechanism,
  explain a figure, or state a measured result.  Do not mix scope disclaimers
  into every result paragraph.
- The default stance is positive systems writing: "AEGIS-Q does X under Y" comes
  before "AEGIS-Q does not claim Z."  Put limitations after the mechanism/result
  they qualify, not before the reader understands the contribution.
- Keep section roles separated.  Abstract states problem, one insight, and
  headline numbers only; Introduction builds pressure and contributions;
  Design names components and invariants from the architecture figure;
  Evaluation explains graph-backed answers.  Do not repeat the same thesis
  paragraph across all four sections.
- Prefer deleting duplicated thesis sentences over adding new disclaimer text.
  If a point already appears in Abstract or Introduction, later sections should
  reference the mechanism/result rather than restating the whole motivation.

Previous-paper logic grammar:

The accepted previous papers repeat their core insight deliberately.  They do
not avoid repetition; they change the role of the repeated point.  ScaleQsim
keeps returning to distributed full-state simulation, and AURORA keeps returning
to tiered-memory execution beyond GPU capacity.  The repetition works because
each section adds a new payload: pressure, failed baseline, mechanism, or
number.  AEGIS-Q must follow the same grammar.

| Section | Allowed repetition role | AEGIS-Q payload | Forbidden shape |
| --- | --- | --- | --- |
| Abstract | Thesis as a result | Edge secure files need one mounted runtime that combines selective encryption, CPU data publication, elastic GPU/PQC maintenance, QoS, and scoped recovery; give headline numbers. | Background tour, limitation ledger, or the same design paragraph copied from Introduction. |
| Introduction | Thesis as a problem/insight | Build the pressure ladder: Jetson edge data is local and sensitive; existing layers split encryption, placement, QoS, and recovery; the mounted FUSE runtime is the central-policy insight; then list contributions. | Starting with D/J/C, TPM, POSIX caveats, artifact names, or implementation flags. |
| Background/Motivation | Thesis as empirical pressure | Show why GPU-everything, CPU-only, block encryption, and app-level hooks are insufficient using UMA contention, 4 KiB records, AES-GCM CPU/GPU sweep, ML-KEM batch behavior, and edge workload shape. | Re-explaining the architecture or defending every reviewer objection. |
| Design | Thesis as component contracts | Start from the overall architecture figure; each subsection is a named box/algorithm with input, decision rule, invariant, fallback, and evaluation closure. | Repeating motivation paragraphs or introducing scripts, environment variables, and one-off fixes as design contributions. |
| Evaluation | Thesis as measured answers | Setup locks hardware/workloads/baselines/exclusions first; each RQ is graph-first and closes one design component with numbers and cause explanation. | Table-heavy proof ledger, artifact inventory, or claims not traceable to figures/logs. |
| Discussion/Limitations | Thesis as bounded scope | After the positive results, state what AEGIS-Q intentionally does not claim: full POSIX, physical power-loss certification, cross-SoC portability, fscrypt completion, or TPM lifecycle automation. | Letting limitations become the paper's first impression or rewriting the thesis as a filesystem-conformance paper. |

Core-insight repetition budget:

1. Abstract repeats the key point once as a compact result claim.
2. Introduction repeats it as the reason existing approaches fail.
3. Design repeats it as the component decomposition from the architecture
   figure.
4. Evaluation repeats it only as measured answers to RQ1--RQ5.
5. Discussion repeats it as scope control, not apology.

The repeated nouns may stay stable: selective mounted runtime, CPU data path,
elastic GPU/PQC lane, storage-visible QoS, and scoped recovery.  The verbs must
change by section: Abstract "provides/measures"; Introduction
"motivates/requires"; Design "implements/enforces/falls back"; Evaluation
"quantifies/attributes/compares"; Discussion "bounds/excludes".

AEGIS-Q paper skeleton to preserve:

1. Abstract: one edge-data pressure sentence; one split-layer limitation
   sentence; one AEGIS-Q mechanism sentence; one headline-result sentence.
2. Introduction: edge secure-file pressure; why mature encryption layers miss
   placement/QoS/recovery visibility; why app/library hooks cannot centralize
   cross-process policy; Figure 1/Table 1 evidence; AEGIS-Q insight; concise
   contributions and scoped non-goals.
3. Background/Motivation: secure storage layers, FUSE as a selective namespace,
   UMA placement pressure, AES-GCM negative control through 1 MiB, ML-KEM
   maintenance opportunity, and edge workload requirements.
4. Design: overall architecture first; then exactly the major boxes:
   foreground CPU data plane and publication, elastic admission controller and
   GPU lane, storage-visible QoS controller, recovery oracle and external
   anchor.
5. Evaluation: setup/hardware/workloads/baselines/exclusions; strict baseline
   and sync ablation; placement and GPU maintenance; Jetson workload breadth;
   recovery; QoS/resource/sensitivity.

Figure/table discipline from the previous papers:

- Intro tables are for capability positioning only.
- Evaluation tables are for setup, parameters, or compact boundary summaries.
- Performance claims use figures with graph interpretation paragraphs.
- Design figures define component names; section titles must reuse those names.
- `\noindent\textbf{...}` blocks inside subsections should name one local
  topic, not act as hidden subsubsection sprawl.

Persistent figure/evaluation strategy:

- Keep Evaluation graph-first.  Every major result paragraph should point to a
  figure and then state the measured result; tables are only for compact setup or
  boundary summaries.
- Use previous-paper-style bold result blocks in Evaluation:
  `\noindent\textbf{...}` followed by the graph interpretation.  Do not let
  long unlabeled paragraphs or artifact inventories carry the argument.
- Split multi-panel results with `subfigure` blocks.  Do not return to one large
  composite image that hides several results inside one bitmap/PDF.  In
  particular, preserve separated panels for evaluation summary, sync ablation,
  Jetson workload breadth, I/O/resource matrix, primitive placement, and
  recovery/QoS/admission detail.
- Keep subfigure spacing tight: use width fractions that nearly fill the column,
  avoid decorative blank space between panels, and prefer `%` line joins or
  minimal `\hfill` only when it prevents overlap.
- Use ordinary one-column `figure` environments for paper figures.  Do not use
  `figure*`/full-width floats for evaluation panels unless a venue-specific
  camera-ready rule explicitly requires it.
- Keep figures small enough to read without dominating a page.  Prefer several
  compact subfigures with short captions over one oversized figure and a long
  table.
- Keep exactly one compact controller-parameter table in Evaluation for
  admission/QoS reproducibility.  Do not expand it into a large artifact ledger;
  defaults and sweep values are enough because result interpretation remains
  graph-first.
- Do not create artifacts unless they feed a paper claim, figure, audit, or
  reviewer-facing measurement.  If a generated figure is replaced, remove the
  unused old figure file instead of leaving both.
- Continue to verify `Paper/main.pdf` is 14 pages, has no undefined references or
  citations, and passes the figure/table, evaluation-completeness,
  claim-evidence, and recurring-review audits after figure changes.

## Paper Length And Design Shape

Target shape: 14 pages of argument-bearing main text.  `Paper/main.pdf` is
currently 14 pages.  Do not compress the paper back into a short prototype
report unless a venue page limit forces it.  The extra space must buy argument
quality, not artifact inventory.

The 14-page budget is intentional.  AEGIS-Q needs room to argue why the runtime
exists before it explains how it is implemented:

- Background/Motivation must show the pressure: Jetson-class UMA contention,
  4 KiB page/record granularity, CPU AES-GCM versus GPU AES-GCM through 1 MiB,
  and cuPQC ML-KEM as the separate elastic win.
- Design must start from the overall architecture/procedure figure, then name
  the components in that figure and explain their contracts.
- Evaluation must close the same claims: dynamic placement, QoS Pareto behavior,
  and scoped recovery/security boundaries.

Do not spend the extra pages on flag descriptions, retained artifact lists,
corner-case POSIX detail, or review-by-review patch history.  Those belong in
Implementation, Limitations, or this checklist when they are needed at all.

Previous-paper design pattern to preserve:

1. Motivation pressure first: show why static CPU-only, GPU-everything, and
   storage-agnostic acceleration fail on Jetson-class UMA edge workloads.
2. Design must follow the `Paper/Previous paper` pattern: a short overview
   paragraph names the key mechanisms, points to their subsection labels, and
   then shows the overall architecture/procedure figure before mechanism
   details.
3. Name each figure component in compact prose immediately after the figure:
   component name, owned boundary, why it matters to the edge-runtime claim,
   and which evaluation row closes it.  Do not add a large component table.
4. Expand only the important named boxes into subsections.  Subsection titles
   must be component or algorithm names that a reader can find in the figure,
   not vague implementation buckets, flags, scripts, or review patches.
5. Inside each mechanism subsection, use the previous-paper style of bold
   procedure blocks (`Logical State Partitioning`, `Per-Task Coordination`,
   `Memory Hierarchy Provisioning`): for AEGIS-Q these blocks should name
   concrete runtime transitions such as admission input, mounted throttle
   action, remount oracle, and external replay anchor.
6. Each design subsection must answer three questions: what boundary it owns,
   why it is necessary for the UMA edge thesis, and which evaluation row closes
   it.  A subsection that cannot point back to the architecture figure and
   forward to an evaluation row belongs in Implementation, Limitations, or the
   checklist, not Design.

Design section page budget:

- First design page: overall architecture figure plus the top-down procedure
  narrative.  A reviewer should understand the mounted path, GPU lane, QoS
  lane, and recovery exposure boundary before seeing algorithms.
- Next half page: prose component contracts.  Every named component must come
  from the figure, not an implementation file or environment variable.  Avoid
  additional tables unless they replace, rather than duplicate, a graph.
- Remaining design pages: only the important named boxes become subsections.
  Each subsection should be readable as a mechanism: inputs, decision rule or
  invariant, failure/fallback behavior, and evaluation closure.

Current Design subsection contract:

| Subsection | Component/algorithm | Evaluation closure |
| --- | --- | --- |
| Overall procedure and component contracts | Full mounted runtime and claim firewall | Design/evaluation isomorphism gate |
| Foreground CPU data plane and publication component | 4 KiB AES-GCM records, generation/AAD, data/journal/checkpoint exposure | strict/epoch, remount, generation, lower-block matrices |
| Elastic admission controller and GPU lane | slack-gated ML-KEM/cuPQC maintenance with CPU fallback | AES-GCM negative control, ML-KEM phase-map, mounted refresh |
| Storage-visible QoS controller | FUSE-visible elastic throttling by class and telemetry | SQLite p99/background Pareto result |
| Recovery oracle and external anchor | remount exposure, tamper/replay-after-advance boundary | tamper/remount/anchor negative-control rows |

Do not add subsections for incidental flags, benchmark scripts, one-off
artifacts, unsupported POSIX corner cases, or review-by-review defensive
patches.  If a new subsection cannot be named from Figure 4 and cannot be
closed by RQ1--RQ5, keep it in Implementation or Limitations instead.

Design expansion rule for the next paper-editing goal:

```text
Do not start with implementation details.  First explain the overall mounted
procedure from Figure 4, then use compact prose component contracts as the
design outline.  Expand only these mechanism names:
1. Foreground CPU data plane and publication component
2. Elastic admission controller and GPU lane
3. Storage-visible QoS controller
4. Recovery oracle and external anchor
Everything else is support code, evaluation method, limitation, or future work.
```

## Current State

Paper:

- `Paper/main.pdf` is a 14-page architecture-first draft.
- Section 3 starts with the overall architecture figure and `Overall procedure
  and component contracts`, opens with a previous-paper-style overview
  paragraph, names the figure components in compact prose contracts, then
  expands those names as mechanism subsections: foreground CPU data plane and
  publication component, elastic admission controller and GPU lane, storage-visible
  QoS controller, and recovery oracle/external anchor.  The FUSE adapter is a
  boundary component, not an independent research mechanism.
- Background includes the 4 KiB--1 MiB AES-GCM CPU/GPU negative-control graph
  and explains the 4 KiB page/record boundary.
- Evaluation closes placement/QoS first; correctness/crash rows support the
  scoped boundary rather than becoming the main thesis.

Runtime default path:

- Ordinary mounts use CPU AES-GCM writeback and data/journal/checkpoint
  publication.
- No default ML-KEM object, KEM keypair, background rekey worker, CUDA AES
  executor preallocation, elastic admission controller, scheduler-policy reload,
  QoS monitor startup, or external freshness anchor.
- These lanes activate only when rekey, QoS, telemetry, admission tracing, or
  explicit GPU diagnostic batches are configured.
- `crypto_plane_claim_guard` verifies both sides: ordinary mount keeps the
  foreground path clean; forced key-plane mount still starts admission/KEM/worker.
- The lower-filesystem contract is data-before-journal sidecar `fdatasync` ordering plus
  checkpoint xattr visibility through the same lower filesystem.  Reordering
  after acknowledged sync, lost xattrs, device-cache behavior, kernel crash, and
  physical power loss remain outside the selected crash model.

Current review-response state after the latest figure/evaluation pass:

```text
submission_defense_ready=True
osdi_strengthening_complete=False
p0_next=O2,O3
p1_next=none
```

This means the scoped edge-runtime claim is defensible, but the draft is not
"perfect" for SOSP/OSDI-style review.  The remaining P0 pressure is not to turn
AEGIS-Q into a full filesystem paper; it is to make the strict-path cost and
methodology/baseline boundary harder to dismiss.

No P0 contradiction is open under the current scoped claim.  O2/O3 remain
OSDI-strengthening work, not blockers that require changing the thesis.

## Latest Review Diagnosis

The repeated weak-reject review is mostly venue-breadth pressure, not a thesis
contradiction.

| Concern | Current answer | Do not do |
| --- | --- | --- |
| Strict FUSE path is slow | Treat as the main engineering target: reduce hot-path overhead while preserving data/journal/checkpoint ordering. | Hide the cost or weaken publication. |
| CPU/GPU placement overhead | CPU fast path for foreground AES-GCM; cheap admission only for GPU-eligible maintenance. | Remove GPU entirely or route every write through admission. |
| Modest GPU workflow gain | Explain X11: primitive cuPQC speedup is large, mounted envelope/FUSE/admission overhead bounds workflow gain. | Claim PQC accelerates ordinary writes. |
| Noisy/stale telemetry | Missing/stale slack, pressure, and deadline failures return CPU; sensitivity rows quantify slow sampling, high threshold, hysteresis, and two-writer fragility. | Present telemetry as an app scheduler or learning policy. |
| Block/coalescing sensitivity | 4 KiB records are the format; bounded coalescing changes amortization only. | Pretend tuning removes data/journal/checkpoint barrier cost. |
| POSIX envelope is narrow | Treat POSIX as mounted-workload guardrails. | Chase shared mmap/full rename/link semantics as the main thesis. |
| Important POSIX modes unsupported | State the compatibility envelope directly: AEGIS-Q is for explicit read/write/fsync edge data paths; apps requiring shared encrypted-file mmap/msync, arbitrary byte-range transactions, or full namespace crash semantics should use mature baseline filesystem encryption. | Present AEGIS-Q as a drop-in POSIX filesystem. |
| No physical power-loss | Claim daemon cutpoints, data/journal/checkpoint matrices, remount oracles, and lower-block interruption only. A bounded power-fault harness with explicit write-cache policy is useful future evidence, not something to imply from current rows. | Call it power-loss/kernel-crash/drive-cache certification. |
| Single Jetson | Jetson-class accelerated UMA is the representative edge target. | Add cross-platform work unless the claim changes. |
| fscrypt missing | Keep environment proof; no measured fscrypt speedup is claimed. Do not substitute a "predicted fscrypt" row for a measured baseline: a prediction cannot close the baseline matrix, and fscrypt does not implement AEGIS-Q's data/journal/checkpoint publication contract. | Delete baselines, invent rows, or present a microbenchmark prediction as a completed filesystem baseline. |
| Baselines | Keep plaintext/lowerfs, gocryptfs, dm-crypt, AEGIS-Q; treat GPU-storage/PQC-only systems as boundary related work. | Remove uncomfortable baselines. |

## Latest Review Delta (2026-07-02)

The new review repeats the same root concern: AEGIS-Q is plausible as an
edge secure file-encryption runtime, but it still looks narrow if the paper is
read as a general encrypted filesystem.  Do not pivot the thesis.  The current
response is graph-driven breadth inside the Jetson edge-runtime contract:
fio, GStreamer frame ingest, FFmpeg/SVT-AV1 video encode, OpenCV frame archive,
MCAP sensor-bag logging, vector spill, SQLite DELETE/FULL, SQLite WAL/FULL,
`dbm.dumb`, model-cache manifest, secure append log, and physical TensorRT/YOLO
co-run evidence.

| Review pressure | Paper/action response | Non-goal |
| --- | --- | --- |
| Dense terminology / local shorthand | Abstract, Introduction, Evaluation, captions, and graph labels should use `data/journal/checkpoint`, `strict publication path`, or `full publication`; reserve `D/J/C` for the Design definition/protocol shorthand only. | Let `D/J/C`, `claim boundary`, or artifact/audit terminology carry the paper argument. |
| Admission/QoS parameters hard to reproduce | Keep Table 2 as the single compact controller-parameter table: GPU batch gate, producer slack, admission budget, pressure thresholds, sampling/hold, and background pressure. | Add a large artifact ledger or move graph interpretation into tables. |
| 4 KiB/fdatasync path is still below gocryptfs | Treat as O3 cost attribution, not a hidden failure: current retained numbers are plaintext 30.24 MiB/s, gocryptfs 21.71 MiB/s, dm-crypt 9.95 MiB/s, and AEGIS-Q full publication 18.14 MiB/s. Sync ablation shows the ceiling: no durable publication 101.90 MiB/s, data-only `fdatasync` 31.62 MiB/s, data+journal `fdatasync` 18.74 MiB/s, full data/journal/checkpoint publication 18.14 MiB/s with 1.76M mounted-operation `fdatasync` calls split across data, journal, and marker metadata. | Hide the loss, remove baselines, or weaken data/journal/checkpoint publication. |
| fscrypt missing | Treat as O2: keep fscrypt environment-blocked with proof; current host has `CONFIG_FS_ENCRYPTION=not_set`, root ext4 encrypt feature unavailable for the repository filesystem, `fscrypt status` nonzero, and no noninteractive root path for a supported frozen-contract run.  Only add a measured row on a supported host. | Claim fscrypt superiority or delete the baseline family. |
| Adoption value despite gocryptfs gap | State the adoption test directly: AEGIS-Q is not for deployments that only need mature encrypted-file throughput. Its value must be shown by end-to-end rows that use data/journal/checkpoint publication, recovery/replay checks, mounted QoS, and elastic ML-KEM maintenance in the same path. | Answer with "not peak throughput" alone or imply universal throughput superiority. |
| End-to-end benefit versus microbenchmarks | Evaluation must be figure-first: CPU/GPU AES-GCM sweep, ML-KEM primitive, mounted rekey workflow, SQLite QoS, recovery/QoS sensitivity, and strict cost boundary. | Let tables or retained artifact lists carry the argument. |
| GPU lane looks too narrow | Keep the claim narrow and measured: GPU/cuPQC is for elastic ML-KEM maintenance; foreground AES-GCM remains CPU because the 4 KiB--1 MiB sweep says so. Current mounted phase-map: 128 files are CPU-favored at 0.84x; 512/1024/2048 files reach 1.68x/2.51x/2.87x only with slack; no-slack stays CPU-equivalent. | Force GPU onto writes just to make the story look more GPU-heavy. |
| ML-KEM workflow looks synthetic | Explain the operational cadence: device enrollment, tenant/camera-group rotation, model-cache credential rollover, and incident-response rewraps create batched envelope refresh work. | Pretend ML-KEM is used for every block or every foreground write. |
| Telemetry may be noisy/adversarial | State that telemetry is not trusted security input: stale/noisy telemetry can lose elastic progress, force CPU fallback, or throttle too much; this is a DoS/background-progress risk, not a plaintext-exposure or publication-bypass risk. | Present telemetry as a secure scheduler, ML policy, or integrity oracle. |
| Frozen p99 looks surprising | State fio methodology: fio 3.36, psync, 4 KiB randrw 70/30, direct=0, fdatasync=1, iodepth=1, numjobs=1, precreated 1 GiB file, one warmup, five measured warm-cache reps, p99=max(read/write clat percentile). | Hide the setup or mix unsupported cold-cache/device-cache rows into the warm-cache result. |
| SQLite confidence | Keep the current confidence boundary explicit: SQLite QoS is a five-run hero median, kernel-control rows are bounded controls, and the separate DB-mode matrix has 40 fresh mounted runs across DELETE/WAL, FULL/NORMAL, and small/large DBs. More repetitions can strengthen confidence but are not a new claim unless actually rerun. | Present the SQLite hero as exhaustive DBMS evidence or imply unmeasured mmap/concurrent-WAL behavior. |
| Concurrency/ABA semantics | Paper now states per-file publish-ticket serialization, disjoint-file independence, file/block/generation/length AAD, checkpoint reachability, and duplicate-generation rejection. | Claim broad POSIX byte-range transactions or arbitrary app-level concurrency. |
| TPM/PCR lifecycle incomplete | Keep replay-after-advance as the result: TPM NV is admin-provisioned, local checkpoint may commit before anchor advance, repeated anchor flushes are idempotent by staged/matching-clear state, and anchor I/O/auth/digest/sequence failures fail closed. Persistent PCR-bound key release, update/rollover, backup/restore, and rollback resistance are future hardening. | Claim hardware-backed credential release, automatic TPM provisioning, or a two-phase lowerfs+TPM commit. |
| P1--P3 lower-fs assumptions | Treat P1--P3 as explicit preconditions for the selected daemon/lower-block recovery model; the paper shows previous/latest committed exposure under those assumptions and reports the ext4/f2fs/XFS kernel-boundary matrix. | Call this physical power-loss, kernel-crash, drive-cache, or arbitrary-xattr certification. |
| Bounded power-fault suggestion | Discussion now names a bounded physical power-fault harness with explicit write-cache policy as future evidence. Do not run or describe it as completed unless the harness actually interrupts power/reboot/device-cache behavior and feeds a new figure. | Rebrand daemon `SIGKILL`, clean-remount, or lower-block fault injection as physical power-fault evidence. |
| Kernel journaling/FSCQ comparison | Position AEGIS-Q on the safety-performance spectrum: stronger than byte-only encryption for mounted publication/remount exposure, weaker than kernel journaling or FSCQ-style verified crash consistency because it assumes P1--P3 and does not control every namespace/writeback/device-cache state. | Claim FSCQ-equivalent proof, full crash consistency, or kernel-filesystem replacement. |
| Kernel I/O/QoS controls | Evaluation must keep the last-ablation comparison against measured Linux controls: `ionice -c 3`, `IOWeight=10`, `IOWriteBandwidthMax`, and `IODeviceLatencyTargetSec`; `io.cost` is an environment boundary on this user-scope kernel.  The argument is file-class/checkpoint-state visibility for this mounted runtime, not that kernel QoS is weak in general. | Stop at `ionice`/`IOWeight`, imply universal scheduler superiority, or hide unsupported `io.cost`. |
| External anchor overread | Say exactly "replay-after-advance fail-closed"; file anchor is a negative control, TPM NV is admin-provisioned, and PCR binding is not a persistent lifecycle. | Claim comprehensive rollback resistance, automatic TPM provisioning, sealed key release, migration/backup policy, or persistent PCR freshness. |
| Read-heavy/multi-writer/resource breadth | Use the targeted I/O matrix: 50/70/90/100 read-ratio fio, 1/2/4 writer clients, and 70/30 daemon RSS/CPU for gocryptfs and AEGIS-Q. | Pretend bounded writer stress alone is a scaling study or infer resource efficiency from thermal observations. |
| Multi-writer/RSS root cause | State the cause: FUSE crossings, per-file publication serialization, append-only sidecar/journal traffic, checkpoint metadata, and retained overwritten records. | Blame GPU admission or imply mature multi-writer scaling. |
| Sidecar/journal space overhead | Report sidecar bytes/RSS plus the long-run overwrite row: 512 same-block 4 KiB overwrite+`fsync` operations grow data sidecars by 4096 B/overwrite and journal sidecars by 192 B/overwrite; unlink reclaims 100% of data+journal sidecar bytes. Still state no online data-sidecar GC/compaction cadence claim. | Hide overwritten ciphertext tails or claim production compaction beyond measured unlink/truncate reclaim. |
| GPU admission false positives/negatives | Paper now includes a deterministic admission-interface long-run: 512 randomized samples, expected=actual CPU/GPU counts 469/43, zero FP/FN, zero target mismatches, zero reason-bit mismatches against the documented policy oracle. This is policy-consistency evidence, not adversarial telemetry integrity. | Claim secure scheduling, adversarial-telemetry robustness, or foreground AES-GCM GPU placement. |
| Accelerator DMA/IOMMU risk | Security must say managed buffers are executor-local, no GPUDirect/RDMA or lowerfs-page registration is used, and compromised kernel/driver/IOMMU/SVA/PASID confused-deputy paths are out of scope. | Claim GPU isolation or storage-DMA safety. |
| Hybrid GPU pipelines and other GPU maintenance | Treat larger async AES-GCM pipelines, integrity-tree recomputation, and large re-encryption windows as future candidates that must preserve the same publication oracle. | Move foreground writes to GPU without a measured crossover and data/journal/checkpoint-compatible recovery proof. |
| POSIX/crash envelope narrow | Keep mounted workload guardrails and selected daemon/data/journal/checkpoint/lower-block model. | Chase mmap, full rename semantics, kernel crash, physical power loss, or drive-cache certification as the current paper. |
| Single Jetson | Keep Jetson-class UMA as representative edge target. | Add cross-platform portability unless the claim changes. |

### Questions-for-Authors Response Map

Use this map when editing the paper so the response stays thesis-aligned instead
of turning into a general filesystem checklist.

| Reviewer question | Current paper answer | Remaining action |
| --- | --- | --- |
| 4 KiB `fdatasync` loss: format vs implementation? | Evaluation now makes this a baseline-plus-ablation result: AEGIS-Q full publication is close to gocryptfs under the frozen contract, and the sync ablation identifies durable publication barriers as the dominant remaining cost. | Improve profiles/implementation only if data/journal/checkpoint publication remains intact; do not hide the row or invent a percentage breakdown. |
| Surprising frozen p99? | Evaluation now names the fio profile and percentile definition, and keeps cold-cache/device-cache rows out of the warm-cache plot. | Use an unlabeled p99 or compare different queueing semantics. |
| Batched ML-KEM cadence? | Background/Evaluation now connect envelope refresh to edge lifecycle events: enrollment, group rotation, credential rollover, and incident-response rewraps. | Treat KEM as per-block encryption or as a mandatory foreground path. |
| SQLite modes, page sizes, other DBs/logging? | Evaluation now separates SQLite QoS hero from a measured DB-mode matrix: 40 fresh mounted AEGIS-Q runs over DELETE/WAL, FULL/NORMAL, and small/large preloaded DBs, plus `dbm.dumb` replay, model-cache manifest, secure append log, and Jetson streaming/sensor/vector rows. | Add more breadth only as real measured rows; do not turn this into shared mmap/WAL, broad DBMS, or POSIX certification. |
| Physical power-fault tests? | Recovery is currently daemon cutpoints, generation faults, lower-block injection, remount oracles, and TPM replay-after-advance. Discussion labels bounded physical power-fault testing as future strengthening, not a current requirement for the edge-runtime claim. | Claim forced-cache or physical power-fault evidence without a measured harness. |
| fscrypt baseline completion? | Scope-out/baseline boundary, not a blocker for the edge-runtime thesis. The paper keeps fscrypt as environment-blocked on this host and does not use a prediction as a replacement for a measured row. Add it only on a supported host with the same frozen fio contract. | Treat a non-Jetson prediction as equivalent to a measured baseline or make fscrypt central to the claim. |
| Noisy/adversarial telemetry and DoS? | Security states telemetry is not trusted: perturbation can over-throttle, defer GPU maintenance, or force CPU fallback, but cannot expose plaintext or bypass publication. | Keep mitigation conservative: fail closed to CPU/delay, not secure scheduling claims. |
| Concurrency/ABA and lock bottlenecks? | Design states per-file publish-ticket serialization, disjoint-file independence, AAD/checkpoint reachability, and duplicate-generation rejection; evaluation reports bounded writer stress. | Do not claim arbitrary app-level concurrency or byte-range transactions. |
| GCM nonce precision? | Design/Security now state the implementation-level layout: nonce is `LE32("AQG1") || LE64(generation)` under one per-file DEK; AAD is `LE64(fileID) || LE64(block) || LE64(generation) || LE32(length)`. Reserved-but-unpublished generations are recorded in the checkpoint high-water mark, skipped on remount, and checked by the no-duplicate-nonce fault verdict. | Do not say fileID/block/generation are squeezed into 96 bits or imply misuse resistance beyond generation-high-water enforcement. |
| Read-heavy and resource metrics? | Paper now includes Figure `fig:io_resource_matrix`: AEGIS-Q read-heavy throughput improves at 90/100% reads, writer scaling remains below gocryptfs, and AEGIS-Q has higher peak RSS but lower daemon CPU in the 70/30 row. | Do not present this short targeted matrix as a long-duration production scaling study. |
| Space amplification and GC? | Implementation states append-sidecar overhead, retained overwritten records, no online data-sidecar GC claim, and direct sidecar/RSS reporting. The new long-run row measures same-block overwrite growth and unlink reclaim; steady-state online compaction and fragmentation cadence remain future work. | Claim production GC/compaction or steady-state space bounds beyond measured behavior. |
| Accelerator DMA confused deputy? | Security now states no lowerfs-page GPU registration, no GPUDirect/RDMA, no SVA/PASID security reliance, and compromised kernel/driver/IOMMU paths out of scope. | Claim GPU isolation or DMA safety without a driver/IOMMU proof. |
| TPM PCR/rollover policy? | Security frames TPM as admin-provisioned replay-after-advance only: software/PCR changes require reprovisioning or resealing, backup/migration cannot copy only the backing directory, and lost mount credentials are unrecoverable. Discussion lists TPM NV/PCR rollover and backup policy as separate future hardening. | No persistent PCR-bound key-release claim without a real lifecycle design. |
| Hybrid CPU/GPU AES-GCM for 256 KiB--1 MiB? | Negative-control graph keeps foreground AES-GCM on CPU through 1 MiB; larger pipelines are future only if publication oracle is unchanged. | Measure before claiming crossover; preserve data/journal/checkpoint publication. |
| Other GPU maintenance beyond ML-KEM? | Paper limits evaluated GPU lane to ML-KEM envelope refresh; Discussion allows GPU maintenance beyond ML-KEM as future work. | Do not imply unmeasured integrity-tree or re-encryption speedups. |
| Portability beyond Jetson/CUDA? | Evaluation says Jetson AGX Thor is representative for placement/QoS, not cross-SoC evidence; Discussion lists portability limits. | Cross-platform rows only if actual host data exists. |
| `fsync`/dir-`fsync`, rename, xattr durability? | Design and Security define data-before-journal sidecar order, checkpoint/xattr visibility, scoped directory-`fsync`, and lower-fs assumptions; Security reports ext4 passing the clean-remount D/J sync, xattr, and rename+dir probes while f2fs/XFS are not configured on this Jetson kernel. | Do not promote to physical power-loss/kernel-crash certification or imply f2fs/XFS were measured. |
| Code/harness release? | Evaluation says retained pipeline regenerates figures from JSON; Discussion names packaged artifact release as future hardening. | Prepare release bundle separately; do not let artifact work displace paper evidence. |

## Closed Gate Register

Keep these closed unless the paper deliberately expands its claim:

| ID | Closure |
| --- | --- |
| O1 | TensorRT/YOLO is retained as physical co-run evidence only; no closed-loop foreground AI p99 recovery claim. |
| O2 | fscrypt is environment-blocked and not reported as measured throughput. |
| O3 | Strict path is the data/journal/checkpoint cost baseline; epoch/group publication is conditional. |
| O4 | Power/thermal rows are observations, not energy-efficiency claims. |
| X1C | Selected daemon/data/journal/checkpoint/remount/lower-block crash model is closed without physical power-loss claims. |
| X2 | Mounted POSIX guardrails cover evaluated workloads; broad POSIX is future work. |
| X8 | Paper spine foregrounds edge UMA placement/QoS over filesystem conformance. |
| X9 | SQLite QoS is a Pareto tradeoff: foreground p99 improves by spending elastic background throughput. |
| X10 | Generation robustness is tied to FileID/block/generation/length AAD, reservation, near-wrap refusal, and bounded writer stress. |
| X11 | ML-KEM/cuPQC break-even explains bounded mounted workflow gain. |
| X13 | Measured baselines stay visible; fscrypt remains unsupported until a real host row exists. |
| X14 | Related work separates storage encryption, GPU-storage, PQC cost models, TEEs, and FUSE overhead by boundary. |
| X15 | Kernel QoS ablation includes `ionice`, `IOWeight`, write-bandwidth, latency-target, and `io.cost` boundary rows without claiming universal scheduler superiority. |

## Baseline And Competitor Strategy

Baseline deletion verdict: no.  Do not delete baselines; hiding the cost boundary is worse than showing where AEGIS-Q loses.

Direct measured baselines: Plaintext/lowerfs, gocryptfs, dm-crypt, AEGIS-Q.
Required unavailable baseline: fscrypt; no measured fscrypt speedup/throughput is claimed.

Related-work competitors: FAST'19 speculative GPU CFS, fscrypt-GPU, GPUstore,
GPUfs, GeminiFS, GPU4FS, GPUDirect Storage, FlashNeuron, Fastensor, SnuQS,
SPDK/cuFile-style storage bypass.

Current baseline sufficiency decision:

- Enough for: scoped edge-runtime claim with authenticated publication,
  placement/QoS, and replay boundary.
- Not enough for: kernel replacement, broad filesystem deployment, direct
  storage/GPU path, or fscrypt superiority.
- Do not remove baselines; reviewers should see where AEGIS-Q loses as well as
  where it adds a different boundary.

## Active Queue

P0 work is open for OSDI-strengthening, but it should stay thesis-aligned:

- O2 baseline boundary: keep fscrypt as unavailable with proof unless a
  supported host is used for a real frozen-contract run.  The current proof is
  kernel/filesystem-level, not a benchmark: `CONFIG_FS_ENCRYPTION=not_set`,
  root ext4 encrypt feature unavailable for the repository filesystem, and
  `fscrypt status` nonzero.  Do not invent or imply a measured fscrypt row.
- O3 strict-path practicality: keep the full data/journal/checkpoint row as the current mounted
  publication path and use sync ablation only for attribution.  Any further
  optimization must preserve AES-GCM records, data/journal/checkpoint ordering,
  checkpoint/recovery, and replay semantics.  Epoch/group publication is
  conditional, not a universal replacement claim.
- Methodology clarity: every Evaluation subsection should be driven by a graph
  or figure and then explain what the graph closes.  Tables are secondary.

Remaining useful engineering work is placement/strict-path overhead:

- Reduce strict/publication/writeback overhead without changing AES-GCM records,
  data/journal/checkpoint ordering, checkpoint/recovery, or replay semantics.
- Preserve the CPU/GPU thesis: foreground AES-GCM stays CPU; GPU/cuPQC stays
  explicit, batched, slack-gated maintenance.
- Do not remove GPU; make admission cheaper and narrower.
- Prefer code changes that remove default-path config parsing, scheduler work,
  tracing, telemetry, allocation, or redundant sidecar work.
- Re-measure only when a code change can plausibly move strict-path or QoS
  numbers.  Do not create artifacts merely to make a checklist row look done.

Current default-path cleanup summary:

- Default FUSE callbacks bypass latency-trace wrappers unless
  `PQC_FUSE_TRACE_PATH` is set.
- Durability timing counters are off unless evidence runs enable them.
- Disabled QoS/admission/scheduler/key-plane/GPU machinery stays out of the
  ordinary mount.
- Open-path QoS xattr inheritance is loaded only when mounted write throttling
  is enabled; ordinary opens keep the default elastic class without the QoS
  sidecar lookup.
- Strict/default reads skip epoch fallback setup unless the fd can actually use
  epoch fallback.
- Default strict readable opens allocate only the journal read cache; the epoch
  lookup cache is allocated only when a committed epoch prefix or writable epoch
  log makes fallback possible.
- Ordinary release skips hidden-unlink sidecar cleanup path copying; marker
  cleanup is prepared only for `.fuse_hidden*` marker names.
- Writes snapshot rekey policy once and avoid rekey checks when the trigger is
  disabled.
- Foreground writes now defer rekey-policy snapshotting until after a successful
  encrypted-buffer write and skip the key-plane decision entirely for plaintext
  tier files.
- Ordinary encrypted writes first check the cached rekey trigger bit; when
  rekey is disabled they do not enter the force/interval policy snapshot path.
- Admission defaults keep the elastic GPU lane conservative: foreground 4 KiB
  AES-GCM records stay CPU-only, the default GPU byte gate is 128 KiB, and
  key-plane GPU use still requires envelope-count/slack/telemetry gates.
- Rekey defaults are aligned with that byte gate: the worker can now collect up
  to 128 envelopes with a 1 ms default elastic collect window, and it skips
  admission-context setup, load sampling, and admission work entirely until the
  candidate ML-KEM batch reaches the configured GPU byte threshold.  Setting
  `PQC_REKEY_BATCH_COLLECT_MS=0` disables that wait for latency-oriented
  diagnostics.
- Successful rekey batches no longer emit per-batch stderr/file logs by
  default; `PQC_REKEY_VERBOSE=1` is reserved for diagnostics, smoke tests, and
  retained key-plane workflow artifact runs that parse rekey events.
- Admission-enabled paths use atomic route counters/telemetry snapshots and a
  cached trace-enabled gate before taking the trace lock.
- Ordinary mounts skip data-plane scheduler byte accounting; the atomic
  scheduler counters are enabled only when admission/scheduler policy is active.
- Crash/fault cutpoints stay compiled in for selected-boundary evidence, but
  default mounts hit only an initialized atomic fast gate unless a cutpoint is
  configured.
- Plane-trace-disabled batch AES-GCM paths skip trace-only byte aggregation, so
  ordinary writeback does not rescan block descriptors just to emit disabled
  counters.
- Explicit GPU AES-GCM batch success keeps the tags produced by the batch crypto
  layer; the flush wrapper no longer recomputes per-block tags on CPU or retries
  CPU fallback outside the batch crypto layer.
- Anchor backend selection is cached; default no-anchor mounts must not re-read
  anchor configuration inside each checkpoint/publication turn.
- Review-acceptance structure gate now requires Jetson-style accelerated UMA to
  be framed as the scoped representative target, not cross-SoC portability.
- Writeback, journal, epoch-log, crypto, path-copy, and flush-batch code have
  been cleaned to avoid repeated full-buffer clearing, duplicate metadata work,
  and unnecessary context reconstruction on ordinary paths.
- Encrypted reads now take the visible-size/generation snapshot once per read
  before scratch acquisition; the old EOF precheck path no longer takes a
  second `commit_lock` on every normal read.
- Encrypted reads now check the visible-size EOF boundary before acquiring read
  scratch, so out-of-range probes do not contend on read scratch buffers.
- Default strict reads no longer copy the marker path; that 4 KiB path copy is
  done only when epoch fallback may need path-based recovery lookup.
- Successful writeback now reuses the logical size already established by the
  publish turn; the flush wrapper no longer reacquires `commit_lock` just to
  copy the same value back into the fd context.
- Writeback snapshots now copy DEK secret material only for authenticated
  encrypted flushes and copy the epoch-log path only when the fd actually has an
  epoch log; ordinary strict snapshots avoid those conditional-plane copies.
- QoS-enabled writeback uses a single throttle gate: the flush path checks the
  cached runtime throttle bit once, then calls the enabled-only throttle helper
  instead of rechecking the same atomic inside the helper.
- No-anchor mounts now skip freshness-window and windowed-file-anchor policy
  parsing; anchor worker startup returns before rereading anchor path when the
  cached backend is disabled.
- Runtime startup now skips freshness-anchor probe and worker start entirely
  when the cached anchor backend is disabled.

Remaining P1 target: publication/barrier cost and measured QoS Pareto behavior.
Do not reopen diagnostic-overhead cleanup unless a profile shows it is material.

Future claim expansions stay closed unless deliberately requested:

| ID | Open only if |
| --- | --- |
| F2 physical power-loss | The paper claims physical durability, reboot/kernel-crash, or drive-cache certification. |
| F3 cross-platform UMA | The paper claims portability beyond Jetson-class representative UMA. |
| F4 persistent PCR lifecycle | The paper claims sealed mount-key release, persistent PCR policy, or rollback resistance. |

## Paper Spine

| Section | Must emphasize | Must not become |
| --- | --- | --- |
| Abstract | UMA pressure, CPU-first data path, elastic GPU/PQC maintenance, SQLite p99 result, scoped non-claims. | Feature ledger. |
| Introduction | Secure file encryption as a placement/QoS/runtime problem. | Full filesystem or pure crash-consistency paper. |
| Background | Existing encryption layers hide placement/QoS; UVM is executor-local; size sweep motivates CPU-first AES-GCM. | GPUDirect/UVM correctness claim. |
| Design | Overall architecture first, prose component contracts second, then named mechanism subsections that mirror the figure. | Implementation inventory before insight. |
| Evaluation | Graph-first placement/QoS/cost/recovery sections; correctness rows bound the system. | Broad workload zoo or table-heavy artifact ledger. |
| Discussion | Future fscrypt/power-loss/PCR/POSIX/kernel work is clearly labeled. | Future work presented as current blocker. |
| Related Work | Direct baselines vs boundary comparisons. | Baseline deletion. |

## Artifact Rule

Before creating any retained artifact, answer:

```text
Which repeated reviewer objection becomes harder to repeat after this artifact exists?
```

If the answer is only "more evidence exists," do not create it.

Allowed now:

- Small paper edits that keep the edge-runtime spine crisp.
- Narrow guard/script updates when a current guard is stale.
- Code changes that reduce ordinary-path overhead without changing claims.

Not allowed now:

- More POSIX, strict-path, ML-KEM, or crash artifacts for already-closed rows.
- Real power-cut, reboot, kernel-crash, drive-cache, or cross-platform campaigns
  unless the paper explicitly expands to those claims.
- Compatibility flag churn for corner cases unrelated to the thesis.

## Verification

For code changes:

```bash
cmake --build build -j$(nproc)
./build/pqc_fuse --self-test
ctest --test-dir build --output-on-failure
python3 code/experiments/run_crypto_plane_trace_smoke.py
python3 code/experiments/build_crypto_plane_claim_guard.py
python3 code/experiments/run_a4_overhead_trace_smoke.py
git diff --check --
```

For paper/claim changes:

```bash
(cd Paper && \
  pdflatex -interaction=nonstopmode -halt-on-error main.tex && \
  bibtex main && \
  pdflatex -interaction=nonstopmode -halt-on-error main.tex && \
  pdflatex -interaction=nonstopmode -halt-on-error main.tex)
python3 code/experiments/build_paper_spine_gate.py
python3 code/experiments/build_recurring_review_elimination_audit.py
python3 code/experiments/build_review_acceptance_structure_audit.py
python3 code/experiments/build_design_eval_isomorphism_audit.py
python3 code/experiments/build_review_response_strategy.py
git diff --check --
```

Expected paper state: at most 14 pages and no undefined citation/reference hits.
The design gate must preserve the previous-paper structure: motivation pressure,
overall architecture/procedure, named mechanism components, and evaluation rows
that close the same mechanisms.

## Goal Prompt

```text
Use /home/thor/skim/pqc_encrpyted_fs/SUBMISSION_CHECKLIST.md as the only live
checklist. Preserve EDGE_FILE_ENCRYPTION_CPU_GPU_UMA_RUNTIME.

Improve AEGIS-Q as an edge secure file-encryption runtime, not a filesystem-
conformance project. Keep the paper centered on Jetson-class UMA placement:
CPU-first AES-GCM authenticated publication, slack-gated ML-KEM/cuPQC
maintenance, executor-local managed memory, storage-visible QoS, and scoped
recovery/replay checks.

Keep the paper at the current 14-page architecture-first shape unless a venue
limit requires cuts.  Use Paper/Previous paper as the structural model:
motivation pressure, overall architecture/procedure figure, short component
contract prose, then mechanism subsections named after the important boxes or
algorithms.  Keep Table 1 as the capability matrix; prefer subfigures over large
tables for evaluation.  The first Design page should let a reviewer map the
figure boxes to the rest of the section without reading implementation details.
Do not let Design become an implementation inventory.

Prefer code changes that reduce strict publication, writeback, QoS, admission,
or default-mount overhead while preserving data/journal/checkpoint publication, AES-GCM record
format, CPU-first foreground writes, and slack-gated GPU maintenance. Reflect
code changes in the paper only when the implementation story changes materially.

Do not reintroduce closed-loop foreground AI QoS recovery, broad POSIX,
physical power-loss, cross-platform portability, persistent PCR-bound freshness,
or fscrypt speedup claims unless explicitly requested with matching evidence.
Do not create new artifacts unless they close a named repeated reviewer
objection.
```
