# Review acceptance/structure audit

- Same-review exact repeat: unlikely for generation robustness, closed-loop foreground non-storage QoS mismatch, ML-KEM break-even, energy/thermal, strict-path hybrid-barrier criticism, unsupported fscrypt-speedup claims, and baseline-deletion criticism; a reviewer may still prefer a measured fscrypt row for OSDI, but it no longer contradicts the scoped paper claim
- Logic structure: mostly aligned but missing at least one first-page/claim-spine anchor
- Accept readiness: not safe to call OSDI/SOSP-ready; the paper is defensible as a scoped edge-runtime result, but the latest review can still repeat the supported-fscrypt baseline objection until that row is implemented or the venue-level baseline claim is removed
- Gates OK: `True`

## Remaining risks

- `related_work_qos_logging`
- `energy_thermal_missing`

## Review map

- `limited_posix_fuse`: bounded_but_repeatable_if_reviewer_demands_deployment
- `mount_credential`: bounded_but_repeatable_if_reviewer_demands_deployment
- `side_channel`: bounded_but_repeatable_if_reviewer_demands_deployment
- `generation_robustness`: low_repeat_risk_after_closeout
- `single_platform_workloads_fscrypt`: low_repeat_risk_after_jetson_workload_suite
- `closed_loop_foreground_nonstorage`: medium_repeat_risk_after_physical_corun_nonclaim
- `qos_tradeoff`: low_repeat_risk_after_closeout
- `mlkem_modest`: low_repeat_risk_after_closeout
- `power_failure`: bounded_but_repeatable_if_reviewer_demands_deployment
- `scoping_heavy`: medium_repeat_risk
- `figures_tables_alignment`: low_repeat_risk_after_figure_table_alignment
- `related_work_qos_logging`: high_repeat_risk_until_next_cursor
- `strict_fuse_impact`: low_repeat_risk_after_closeout
- `closed_loop_foreground_nonstorage_core_motivation`: medium_repeat_risk_after_physical_corun_nonclaim
- `fscrypt_baseline_supported`: low_repeat_risk_after_closeout
- `energy_thermal_missing`: high_repeat_risk_for_osdi_until_claim_removed_or_new_evidence
- `kernel_integration_path`: medium_repeat_risk_future_kernel_claim_only
- `competitor_boundary`: medium_repeat_risk

## Previous-paper pattern

- `_Accepted___FGCS_2024__AS2.pdf` (accepted/camera): pressure=True, fig/table=False, insight=True, headline=True
- `_Accepted___SIGMETRICS_26__ScaleQsim__Highly_Scalable_Quantum_Circuit_Simulation_Framework_for_Exascale_HPC_Systems__KCJ_.pdf` (accepted/camera): pressure=True, fig/table=False, insight=True, headline=True
- `_Camera_Ready___ICDCS_26__AURORA_Q__Q_Simulation_Offloading__KCJ_.pdf` (accepted/camera): pressure=True, fig/table=False, insight=True, headline=True
- `_Camera_Ready___ICDCS_26__CITADEL.pdf` (accepted/camera): pressure=True, fig/table=False, insight=True, headline=True
- `_Rejected___IPDPS_2025__TSALA.pdf` (rejected): pressure=True, fig/table=False, insight=True, headline=True
- `previous paper.pdf` (other): pressure=True, fig/table=False, insight=True, headline=True
