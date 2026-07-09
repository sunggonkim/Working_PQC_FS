#!/usr/bin/env python3
"""Audit that every main-paper figure/table answers an RQ or design obligation."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "Paper"
DEFAULT_OUT = ROOT / "artifacts" / "reports" / "figure_table_obligations"

PAPER_SOURCES = [
    "Paper/1_Introduction.tex",
    "Paper/2_Background.tex",
    "Paper/3_Design.tex",
    "Paper/7_Implementation_Details.tex",
    "Paper/8_Security_Analysis.tex",
    "Paper/4_Evaluation.tex",
    "Paper/10_Discussion_and_Limitations.tex",
    "Paper/5_Related_Works.tex",
    "Paper/6_Conclusion.tex",
]

EXPECTED_OBLIGATIONS = {
    "fig:first_page_qos": {
        "kind": "RQ5",
        "obligation": "first-page frozen baseline and strict-publication boundary",
        "caption_terms": ["Frozen-contract", "baseline", "strict"],
    },
    "tab:capability_matrix": {
        "kind": "design",
        "obligation": "capability table defining the mounted edge-runtime gap",
        "caption_terms": ["Capability", "mounted edge-runtime gap"],
    },
    "tab:controller_parameters": {
        "kind": "setup/RQ5",
        "obligation": "compact reproducibility table for admission and QoS parameters",
        "caption_terms": ["Admission", "QoS", "parameters"],
    },
    "fig:overall_procedure": {
        "kind": "design",
        "obligation": "architecture and plane-separation figure",
        "caption_terms": ["runtime architecture", "planes"],
    },
    "fig:djc_state_machine": {
        "kind": "design",
        "obligation": "data/journal/checkpoint/xattr publication state machine",
        "caption_terms": ["publication protocol", "tails without J"],
    },
    "fig:problem_boundary": {
        "kind": "motivation",
        "obligation": "problem boundary for the edge-runtime thesis",
        "caption_terms": ["Motivating boundary", "authenticated publication"],
    },
    "fig:dataplane_negative_control": {
        "kind": "motivation/RQ2",
        "obligation": "AES-GCM data-plane size sweep motivating CPU-first placement",
        "caption_terms": ["AES-GCM", "4~KiB", "1~MiB"],
    },
    "fig:evaluation_summary": {
        "kind": "RQ2/RQ3/RQ5",
        "obligation": "evaluation spine across cost, QoS, and key-plane placement",
        "caption_terms": ["Evaluation summary", "key-plane", "SQLite", "frozen baseline"],
    },
    "fig:sync_ablation": {
        "kind": "RQ5",
        "obligation": "authenticated-publication sync ablation",
        "caption_terms": ["sync ablation", "strict", "data/journal/checkpoint"],
    },
    "fig:verified_microbench": {
        "kind": "RQ1",
        "obligation": "verified primitive placement graph for CPU/GPU/PQC policy",
        "caption_terms": ["Primitive placement", "AES-GCM", "ML-KEM"],
    },
    "fig:publication_cost_detail": {
        "kind": "RQ2/RQ5",
        "obligation": "Jetson edge workload suite breadth and measured scope",
        "caption_terms": ["Jetson edge workload", "GStreamer", "OpenCV", "MCAP"],
    },
    "fig:tensorrt_corun_stress": {
        "kind": "RQ3/RQ5",
        "obligation": "physical TensorRT/YOLO co-run stress row",
        "caption_terms": ["Physical TensorRT/YOLO", "co-run stress"],
    },
    "fig:io_resource_matrix": {
        "kind": "RQ3/RQ5",
        "obligation": "read-heavy, writer-scaling, and resource-footprint breadth matrix",
        "caption_terms": ["I/O/resource matrix", "read-ratio", "writer clients", "CPU/RSS"],
    },
    "fig:resource_contention_closeout": {
        "kind": "RQ3/RQ5",
        "obligation": "resource footprint, telemetry overhead, and post-remount read contention closeout",
        "caption_terms": ["Resource and contention closeout", "telemetry", "sidecar", "remount"],
    },
    "fig:recovery_qos_detail": {
        "kind": "RQ2/RQ3/RQ4",
        "obligation": "recovery oracle, QoS sensitivity, and elastic GPU admission detail",
        "caption_terms": ["Recovery", "QoS", "admission", "GPU"],
    },
    "fig:sqlite_mode_matrix": {
        "kind": "RQ5",
        "obligation": "SQLite durability-mode and DB-size breadth beyond the QoS hero row",
        "caption_terms": ["SQLite durability-mode", "DB-size", "DELETE", "WAL"],
    },
    "tab:lowerfs_matrix": {
        "kind": "security/RQ4",
        "obligation": "lower-filesystem boundary for the D/J/C crash model",
        "caption_terms": ["Lower-filesystem", "D/J/C", "power-loss"],
    },
}

PATH_LIST_PATTERNS = [
    r"artifacts\s*/",
    r"Raw data\s*:",
    r"Raw captures\s*:",
]

ALLOWED_ALIAS_LABELS = {"tab:applicability_boundary"}

MIN_SUBFIGURES = {
    "fig:evaluation_summary": 3,
    "fig:sync_ablation": 2,
    "fig:publication_cost_detail": 2,
    "fig:io_resource_matrix": 3,
    "fig:resource_contention_closeout": 3,
    "fig:verified_microbench": 2,
    "fig:recovery_qos_detail": 3,
}

EVAL_TEXTBF_REQUIRED = [
    "Headline result",
    "Publication-barrier attribution",
    "Placement rule",
    "Jetson workload breadth",
    "Read-heavy behavior",
    "Writer scaling and footprint",
    "Resource and read-contention closeout",
    "Recovery oracle",
]


def relpath(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def strip_latex_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        out = []
        escaped = False
        for char in line:
            if char == "%" and not escaped:
                break
            out.append(char)
            escaped = char == "\\" and not escaped
            if char != "\\":
                escaped = False
        lines.append("".join(out))
    return "\n".join(lines) + "\n"


def extract_balanced_brace(text: str, start: int) -> str | None:
    brace = text.find("{", start)
    if brace < 0:
        return None
    depth = 0
    for idx in range(brace, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1:idx]
    return None


def normalize(text: str) -> str:
    return " ".join(text.split())


def extract_caption(env_body: str) -> str:
    captions = []
    pos = 0
    while True:
        pos = env_body.find(r"\caption", pos)
        if pos < 0:
            break
        captions.append(extract_balanced_brace(env_body, pos) or "")
        pos += len(r"\caption")
    return normalize(" ".join(captions))


def run_pdfinfo_pages(path: Path) -> int | None:
    proc = subprocess.run(["pdfinfo", str(path)], check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for line in proc.stdout.splitlines():
        if line.startswith("Pages:"):
            return int(line.split(":", 1)[1].strip())
    return None


def extract_environments(path: Path) -> list[dict[str, Any]]:
    text = strip_latex_comments(read_text(path))
    rows: list[dict[str, Any]] = []
    pattern = re.compile(r"\\begin\{(figure\*?|table\*?)\}(.*?)\\end\{\1\}", re.S)
    for match in pattern.finditer(text):
        body = match.group(2)
        labels = re.findall(r"\\label\{([^}]+)\}", body)
        label = labels[0] if labels else None
        rows.append({
            "path": relpath(path),
            "line": text[:match.start()].count("\n") + 1,
            "environment": match.group(1),
            "label": label,
            "extra_labels": labels[1:],
            "caption": extract_caption(body),
            "subfigure_count": len(re.findall(r"\\begin\{subfigure\}", body)),
            "includegraphics_count": len(re.findall(r"\\includegraphics", body)),
        })
    return rows


def contains_terms(text: str, terms: list[str]) -> bool:
    lowered = text.lower()
    return all(term.lower() in lowered for term in terms)


def reference_count(full_text: str, label: str) -> int:
    pattern = re.compile(r"\\(?:ref|pageref|autoref)\{" + re.escape(label) + r"\}")
    return len(pattern.findall(full_text))


def path_list_hits(source_texts: dict[str, str]) -> list[dict[str, str]]:
    hits = []
    for source, text in source_texts.items():
        for line_no, line in enumerate(text.splitlines(), start=1):
            for pattern in PATH_LIST_PATTERNS:
                if re.search(pattern, line, re.IGNORECASE):
                    hits.append({
                        "path": source,
                        "line": line_no,
                        "pattern": pattern,
                        "text": normalize(line.strip()),
                    })
    return hits


def evaluation_textbf_checks(eval_text: str) -> dict[str, Any]:
    found = {
        term: (rf"\noindent\textbf{{{term}.}}" in eval_text
               or rf"\noindent\textbf{{{term}}}" in eval_text)
        for term in EVAL_TEXTBF_REQUIRED
    }
    count = len(re.findall(r"\\noindent\\textbf\{", eval_text))
    return {
        "required_terms": found,
        "required_terms_present": all(found.values()),
        "textbf_count": count,
        "enough_textbf_blocks": count >= len(EVAL_TEXTBF_REQUIRED),
    }


def build_report() -> dict[str, Any]:
    source_texts = {
        source: strip_latex_comments(read_text(ROOT / source))
        for source in PAPER_SOURCES
    }
    full_text = "\n".join(source_texts.values())
    envs = []
    for source in PAPER_SOURCES:
        envs.extend(extract_environments(ROOT / source))

    full_width_floats = [row for row in envs if row["environment"].endswith("*")]
    labels = [row["label"] for row in envs if row["label"]]
    duplicate_labels = sorted({label for label in labels if labels.count(label) > 1})
    found = set(labels)
    expected = set(EXPECTED_OBLIGATIONS)

    rows = []
    for env in envs:
        label = env["label"]
        obligation = EXPECTED_OBLIGATIONS.get(label or "")
        caption_terms_present = (
            bool(obligation) and contains_terms(env["caption"], obligation["caption_terms"])
        )
        ref_count = reference_count(full_text, label) if label else 0
        allowed_extra_labels = set(env["extra_labels"]).issubset(ALLOWED_ALIAS_LABELS)
        min_subfigures = MIN_SUBFIGURES.get(label or "")
        subfigure_requirement_present = (
            min_subfigures is None or env["subfigure_count"] >= min_subfigures
        )
        rows.append({
            **env,
            "kind": obligation["kind"] if obligation else None,
            "obligation": obligation["obligation"] if obligation else None,
            "caption_terms": obligation["caption_terms"] if obligation else [],
            "caption_terms_present": caption_terms_present,
            "reference_count": ref_count,
            "min_subfigures": min_subfigures,
            "subfigure_requirement_present": subfigure_requirement_present,
            "passes": bool(label)
            and bool(obligation)
            and allowed_extra_labels
            and caption_terms_present
            and ref_count > 0
            and subfigure_requirement_present,
        })

    violations = []
    if found != expected:
        missing = sorted(expected - found)
        extra = sorted(found - expected)
        if missing:
            violations.append(f"missing expected figure/table labels: {', '.join(missing)}")
        if extra:
            violations.append(f"unexpected figure/table labels: {', '.join(extra)}")
    if duplicate_labels:
        violations.append(f"duplicate figure/table labels: {', '.join(duplicate_labels)}")
    if full_width_floats:
        violations.append("main paper still contains figure*/table* full-width floats")
    for row in rows:
        if not row["passes"]:
            violations.append(f"figure/table obligation failed for {row['label'] or row['path']}")

    path_hits = path_list_hits(source_texts)
    if path_hits:
        violations.append("rendered paper source still contains artifact/raw path-list text")

    textbf_checks = evaluation_textbf_checks(source_texts["Paper/4_Evaluation.tex"])
    if not textbf_checks["required_terms_present"] or not textbf_checks["enough_textbf_blocks"]:
        violations.append("Evaluation is missing persistent previous-paper-style textbf result blocks")

    pages = run_pdfinfo_pages(PAPER / "main.pdf")
    if pages is None or pages > 14:
        violations.append("Paper/main.pdf exceeds 14 pages")

    return {
        "schema_version": 1,
        "scope": [
            "all figure/table environments in the main paper inputs",
            "one obligation mapping per figure/table label",
            "caption text names the RQ/design obligation rather than a raw artifact path",
            "multi-panel evaluation figures remain split into explicit subfigure blocks",
            "evaluation figures use ordinary one-column figure/table floats, not figure*/table*",
            "Evaluation keeps previous-paper-style textbf result paragraphs",
            "labels are referenced from the paper and Paper/main.pdf has at most 14 pages",
        ],
        "expected_labels": sorted(EXPECTED_OBLIGATIONS),
        "found_labels": sorted(found),
        "figure_tables": rows,
        "duplicate_labels": duplicate_labels,
        "full_width_floats": full_width_floats,
        "rendered_path_list_hits": path_hits,
        "evaluation_textbf_checks": textbf_checks,
        "checks": {
            "all_expected_labels_present": found == expected,
            "no_duplicate_labels": not duplicate_labels,
            "no_full_width_star_floats": not full_width_floats,
            "all_figure_tables_have_obligations": all(row["passes"] for row in rows),
            "no_rendered_artifact_path_lists": not path_hits,
            "evaluation_has_textbf_result_blocks": (
                textbf_checks["required_terms_present"] and textbf_checks["enough_textbf_blocks"]
            ),
            "paper_pages_le_14": pages is not None and pages <= 14,
        },
        "pages": pages,
        "violations": violations,
        "overall_pass": not violations,
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Figure/table obligation audit",
        "",
        f"- Overall pass: `{report['overall_pass']}`",
        f"- Paper pages: `{report['pages']}`",
        f"- Figure/table count: `{len(report['figure_tables'])}`",
        "",
        "## Obligations",
        "",
        "| Label | Source | Kind | Obligation | Caption terms | Subfigures | References | Pass |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["figure_tables"]:
        lines.append(
            f"| `{row['label']}` | `{row['path']}:{row['line']}` | "
            f"`{row['kind']}` | {row['obligation']} | "
            f"`{row['caption_terms_present']}` | `{row['subfigure_count']}` | "
            f"`{row['reference_count']}` | `{row['passes']}` |"
        )

    lines += [
        "",
        "## Evaluation Style",
        "",
        f"- Textbf result block count: `{report['evaluation_textbf_checks']['textbf_count']}`",
        "",
        "| Required block | Present |",
        "| --- | ---: |",
    ]
    for term, present in report["evaluation_textbf_checks"]["required_terms"].items():
        lines.append(f"| `{term}` | `{present}` |")

    lines += [
        "",
        "## Checks",
        "",
        "| Check | Pass |",
        "| --- | ---: |",
    ]
    for name, passed in report["checks"].items():
        lines.append(f"| `{name}` | `{passed}` |")

    if report["rendered_path_list_hits"]:
        lines += ["", "## Rendered Path-List Hits", ""]
        for hit in report["rendered_path_list_hits"]:
            lines.append(f"- `{hit['path']}:{hit['line']}` `{hit['pattern']}`: {hit['text']}")

    if report["full_width_floats"]:
        lines += ["", "## Full-Width Float Hits", ""]
        for hit in report["full_width_floats"]:
            lines.append(
                f"- `{hit['path']}:{hit['line']}` `{hit['environment']}` "
                f"`{hit['label']}`"
            )

    if report["violations"]:
        lines += ["", "## Violations", ""]
        lines += [f"- {v}" for v in report["violations"]]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    report = build_report()
    json_path = args.out / "figure_table_obligations.json"
    md_path = args.out / "figure_table_obligations.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(report, md_path)
    print(json.dumps({
        "out_dir": relpath(args.out),
        "overall_pass": report["overall_pass"],
        "pages": report["pages"],
        "figure_tables": len(report["figure_tables"]),
        "violations": len(report["violations"]),
    }, indent=2, sort_keys=True))
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
