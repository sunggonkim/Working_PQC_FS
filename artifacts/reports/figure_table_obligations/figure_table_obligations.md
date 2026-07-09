# Figure/table obligation audit

- Overall pass: `True`
- Paper pages: `14`
- Figure/table count: `17`

## Obligations

| Label | Source | Kind | Obligation | Caption terms | Subfigures | References | Pass |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `fig:first_page_qos` | `Paper/1_Introduction.tex:45` | `RQ5` | first-page frozen baseline and strict-publication boundary | `True` | `0` | `2` | `True` |
| `tab:capability_matrix` | `Paper/1_Introduction.tex:53` | `design` | capability table defining the mounted edge-runtime gap | `True` | `0` | `1` | `True` |
| `fig:problem_boundary` | `Paper/2_Background.tex:49` | `motivation` | problem boundary for the edge-runtime thesis | `True` | `0` | `1` | `True` |
| `fig:dataplane_negative_control` | `Paper/2_Background.tex:97` | `motivation/RQ2` | AES-GCM data-plane size sweep motivating CPU-first placement | `True` | `0` | `3` | `True` |
| `fig:overall_procedure` | `Paper/3_Design.tex:10` | `design` | architecture and plane-separation figure | `True` | `0` | `5` | `True` |
| `fig:djc_state_machine` | `Paper/3_Design.tex:36` | `design` | data/journal/checkpoint/xattr publication state machine | `True` | `0` | `1` | `True` |
| `tab:lowerfs_matrix` | `Paper/8_Security_Analysis.tex:17` | `security/RQ4` | lower-filesystem boundary for the D/J/C crash model | `True` | `0` | `2` | `True` |
| `fig:evaluation_summary` | `Paper/4_Evaluation.tex:22` | `RQ2/RQ3/RQ5` | evaluation spine across cost, QoS, and key-plane placement | `True` | `3` | `4` | `True` |
| `fig:sync_ablation` | `Paper/4_Evaluation.tex:47` | `RQ5` | authenticated-publication sync ablation | `True` | `2` | `2` | `True` |
| `fig:publication_cost_detail` | `Paper/4_Evaluation.tex:71` | `RQ2/RQ5` | Jetson edge workload suite breadth and measured scope | `True` | `2` | `2` | `True` |
| `fig:tensorrt_corun_stress` | `Paper/4_Evaluation.tex:88` | `RQ3/RQ5` | physical TensorRT/YOLO co-run stress row | `True` | `0` | `3` | `True` |
| `fig:io_resource_matrix` | `Paper/4_Evaluation.tex:96` | `RQ3/RQ5` | read-heavy, writer-scaling, and resource-footprint breadth matrix | `True` | `3` | `2` | `True` |
| `fig:resource_contention_closeout` | `Paper/4_Evaluation.tex:118` | `RQ3/RQ5` | resource footprint, telemetry overhead, and post-remount read contention closeout | `True` | `3` | `1` | `True` |
| `fig:verified_microbench` | `Paper/4_Evaluation.tex:140` | `RQ1` | verified primitive placement graph for CPU/GPU/PQC policy | `True` | `2` | `1` | `True` |
| `fig:recovery_qos_detail` | `Paper/4_Evaluation.tex:185` | `RQ2/RQ3/RQ4` | recovery oracle, QoS sensitivity, and elastic GPU admission detail | `True` | `3` | `4` | `True` |
| `fig:sqlite_mode_matrix` | `Paper/4_Evaluation.tex:228` | `RQ5` | SQLite durability-mode and DB-size breadth beyond the QoS hero row | `True` | `0` | `2` | `True` |
| `tab:controller_parameters` | `Paper/4_Evaluation.tex:242` | `setup/RQ5` | compact reproducibility table for admission and QoS parameters | `True` | `0` | `2` | `True` |

## Evaluation Style

- Textbf result block count: `20`

| Required block | Present |
| --- | ---: |
| `Headline result` | `True` |
| `Publication-barrier attribution` | `True` |
| `Placement rule` | `True` |
| `Jetson workload breadth` | `True` |
| `Read-heavy behavior` | `True` |
| `Writer scaling and footprint` | `True` |
| `Resource and read-contention closeout` | `True` |
| `Recovery oracle` | `True` |

## Checks

| Check | Pass |
| --- | ---: |
| `all_expected_labels_present` | `True` |
| `no_duplicate_labels` | `True` |
| `no_full_width_star_floats` | `True` |
| `all_figure_tables_have_obligations` | `True` |
| `no_rendered_artifact_path_lists` | `True` |
| `evaluation_has_textbf_result_blocks` | `True` |
| `paper_pages_le_14` | `True` |
