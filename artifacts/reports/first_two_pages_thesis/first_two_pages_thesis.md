# First-two-pages positive-thesis audit

- Overall pass: `True`
- Paper pages: `13`

## Source Anchors

| Anchor | Source | Present |
| --- | --- | ---: |
| `pressure_result` | `Paper/1_Introduction.tex:39` | `True` |
| `capability_table` | `Paper/1_Introduction.tex:46` | `True` |
| `concrete_gap` | `Paper/1_Introduction.tex:70` | `True` |
| `central_thesis` | `Paper/1_Introduction.tex:26` | `True` |
| `design_insight` | `Paper/1_Introduction.tex:95` | `True` |
| `contribution_intro` | `Paper/1_Introduction.tex:97` | `True` |
| `contribution_c1` | `Paper/1_Introduction.tex:99` | `True` |
| `contribution_c2` | `Paper/1_Introduction.tex:100` | `True` |
| `contribution_c3` | `Paper/1_Introduction.tex:101` | `True` |
| `contribution_c4` | `Paper/1_Introduction.tex:102` | `True` |
| `not_weaker_component_stack` | `Paper/2_Background.tex:26` | `True` |

## Compiled PDF Checks

| Check | Present |
| --- | ---: |
| `first_page_pressure_figure` | `True` |
| `first_page_capability_table` | `True` |
| `first_two_pages_gap` | `True` |
| `first_two_pages_thesis` | `True` |
| `first_two_pages_contributions` | `True` |

## Forbidden First-Page Terms

- Hits: `[]`

## Support Gates

| Gate | Present | Overall pass | Violations |
| --- | ---: | ---: | ---: |
| `artifacts/reports/paper_spine_gate/paper_spine_gate.json` | `True` | `True` | `0` |
| `artifacts/reports/hero_result_contract/hero_result_contract.json` | `True` | `True` | `0` |
| `artifacts/reports/novelty_isolation/novelty_isolation.json` | `True` | `True` | `0` |
| `artifacts/reports/accepted_paper_structure_audit/accepted_paper_structure_audit.json` | `True` | `True` | `0` |

## Checks

| Check | Pass |
| --- | ---: |
| `paper_pages_le_13` | `True` |
| `source_anchors_present` | `True` |
| `compiled_first_two_pages_present` | `True` |
| `no_overstrong_freshness_root_language` | `True` |
| `positive_contributions_before_defensive_scope` | `True` |
| `support_gates_pass` | `True` |
