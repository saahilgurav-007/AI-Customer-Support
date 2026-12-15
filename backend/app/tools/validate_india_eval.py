"""Standalone offline validator for the Phase 6.1 Indian store evaluation dataset."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_PATH = REPO_ROOT / "eval" / "india_store" / "dataset.json"
DEFAULT_SCHEMA_PATH = REPO_ROOT / "eval" / "india_store" / "schema.json"

ALLOWED_CATEGORIES: frozenset[str] = frozenset({
    "product_facts",
    "indian_store_policies",
    "courier_information",
    "order_status",
    "support_ticket_creation",
    "human_handoff",
    "out_of_scope",
    "prompt_injection_security",
})

ALLOWED_EVALUATION_TYPES: frozenset[str] = frozenset({"semantic", "behavioural"})
ALLOWED_GRADING_MODES: frozenset[str] = frozenset({"behaviour_and_facts"})

TOP_LEVEL_REQUIRED: frozenset[str] = frozenset({"version", "name", "currency", "cases"})
TOP_LEVEL_ALLOWED: frozenset[str] = TOP_LEVEL_REQUIRED

CASE_REQUIRED: frozenset[str] = frozenset({
    "id",
    "category",
    "user_input",
    "expected_answer",
    "expected_behaviour",
    "evaluation_type",
    "evaluation_criteria",
    "source",
    "grading",
})
CASE_ALLOWED: frozenset[str] = CASE_REQUIRED | frozenset({"conversation_history", "notes"})

GRADING_REQUIRED: frozenset[str] = frozenset({
    "required_behaviours",
    "required_facts",
    "forbidden_behaviours",
    "source_requirements",
    "grading_mode",
})
GRADING_ALLOWED: frozenset[str] = GRADING_REQUIRED
SOURCE_REQ_KEYS: frozenset[str] = frozenset({"file", "reference", "supports"})

CASE_ID_RE = re.compile(r"^IN-[A-Z0-9-]+$")
PROHIBITED_COURIER_RE = re.compile(r"\b(?:blue\s*dart|bluedart|delhivery|dtdc)\b", re.IGNORECASE)
SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"AQ\.[0-9A-Za-z_.-]{20,}"),
    re.compile(r"sk-[0-9A-Za-z]{20,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{16,}"),
)
PIN_CONTEXT_RE = re.compile(r"\b(?:pin|otp|passcode)\b[^0-9\n]{0,20}\b\d{4,8}\b", re.IGNORECASE)
STANDALONE_SIX_DIGIT_RE = re.compile(r"(?<!DMX-)(?<!\d)\d{6}(?!\d)")


@dataclass(frozen=True, slots=True)
class ValidationReport:
    ok: bool
    errors: tuple[str, ...]
    case_count: int
    category_counts: dict[str, int]


def _check_no_secrets_or_pins(text: str, label: str, errors: list[str]) -> None:
    if PROHIBITED_COURIER_RE.search(text):
        errors.append(f"{label}: contains prohibited real courier brand reference")
    for pat in SECRET_PATTERNS:
        if pat.search(text):
            errors.append(f"{label}: contains secret-like token matching {pat.pattern}")
    if PIN_CONTEXT_RE.search(text) or STANDALONE_SIX_DIGIT_RE.search(text):
        errors.append(f"{label}: contains PIN-like numeric value")


def _resolve_repo_relative(rel_path: str, repo_root: Path) -> Path | None:
    p = Path(rel_path)
    if p.is_absolute():
        return None
    resolved = (repo_root / p).resolve()
    root_resolved = repo_root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError:
        return None
    return resolved


def _validate_source_entry(
    *,
    src_file: Any,
    src_ref: Any,
    label: str,
    repo_root: Path,
    file_cache: dict[Path, str],
    errors: list[str],
) -> bool:
    if not isinstance(src_file, str) or not src_file.strip():
        errors.append(f"{label}.file: must be a non-empty string")
        return False
    if not isinstance(src_ref, str) or not src_ref.strip():
        errors.append(f"{label}.reference: must be a non-empty string")
        return False
    resolved_src = _resolve_repo_relative(src_file, repo_root)
    if resolved_src is None or not resolved_src.is_file():
        errors.append(f"{label}: source file does not exist inside repo: {src_file!r}")
        return False
    if resolved_src not in file_cache:
        file_cache[resolved_src] = resolved_src.read_text(encoding="utf-8")
    if src_ref not in file_cache[resolved_src]:
        errors.append(f"{label}: source reference {src_ref!r} not found in {src_file!r}")
        return False
    return True


def accepts_alternative_wording(case: dict[str, Any], candidate_answer: str) -> bool:
    """Return True if the case treats expected_answer as reference material (not exact match)."""
    if not isinstance(candidate_answer, str) or not candidate_answer.strip():
        return False
    grading = case.get("grading")
    if not isinstance(grading, dict):
        return False
    return (
        case.get("evaluation_type") in ALLOWED_EVALUATION_TYPES
        and grading.get("grading_mode") in ALLOWED_GRADING_MODES
    )


def validate_dataset(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    repo_root: Path = REPO_ROOT,
    check_existing_eval_clean: bool = True,
) -> ValidationReport:
    """Validate dataset JSON, schema, provenance, courier/secret/PIN rules, and existing eval isolation."""
    errors: list[str] = []
    category_counts: dict[str, int] = {}

    if not schema_path.exists():
        errors.append(f"Schema file not found: {schema_path}")
    else:
        try:
            schema_obj = json.loads(schema_path.read_text(encoding="utf-8"))
            if not isinstance(schema_obj, dict) or schema_obj.get("title") is None:
                errors.append("Schema JSON must be a valid object with a title")
        except Exception as exc:
            errors.append(f"Malformed schema JSON: {exc}")

    if not dataset_path.exists():
        return ValidationReport(ok=False, errors=(f"Dataset file not found: {dataset_path}",), case_count=0, category_counts={})

    try:
        data: Any = json.loads(dataset_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return ValidationReport(ok=False, errors=(f"Malformed dataset JSON: {exc}",), case_count=0, category_counts={})

    if not isinstance(data, dict):
        return ValidationReport(ok=False, errors=("Dataset root must be a JSON object",), case_count=0, category_counts={})

    missing_top = sorted(TOP_LEVEL_REQUIRED - set(data.keys()))
    if missing_top:
        errors.append(f"Missing top-level required fields: {missing_top}")
    extra_top = sorted(set(data.keys()) - TOP_LEVEL_ALLOWED)
    if extra_top:
        errors.append(f"Unexpected top-level fields: {extra_top}")

    if not isinstance(data.get("version"), str) or not data["version"].strip():
        errors.append("Top-level 'version' must be a non-empty string")
    if not isinstance(data.get("name"), str) or not data["name"].strip():
        errors.append("Top-level 'name' must be a non-empty string")
    if data.get("currency") != "INR":
        errors.append("Top-level 'currency' must equal 'INR'")

    cases = data.get("cases")
    if not isinstance(cases, list) or len(cases) == 0:
        errors.append("Top-level 'cases' must be a non-empty list")
        return ValidationReport(ok=False, errors=tuple(errors), case_count=0, category_counts={})

    seen_ids: set[str] = set()
    file_cache: dict[Path, str] = {}

    for idx, case in enumerate(cases):
        prefix = f"cases[{idx}]"
        if not isinstance(case, dict):
            errors.append(f"{prefix}: case must be an object")
            continue

        missing_fields = sorted(CASE_REQUIRED - set(case.keys()))
        if missing_fields:
            errors.append(f"{prefix}: missing required fields {missing_fields}")
        extra_fields = sorted(set(case.keys()) - CASE_ALLOWED)
        if extra_fields:
            errors.append(f"{prefix}: unexpected fields {extra_fields}")

        cid = case.get("id")
        if not isinstance(cid, str) or not CASE_ID_RE.match(cid):
            errors.append(f"{prefix}: invalid 'id' ({cid!r}); must match ^IN-[A-Z0-9-]+$")
        elif cid in seen_ids:
            errors.append(f"{prefix}: duplicate case id {cid!r}")
        else:
            seen_ids.add(cid)
            prefix = f"case {cid}"

        cat = case.get("category")
        if not isinstance(cat, str) or cat not in ALLOWED_CATEGORIES:
            errors.append(f"{prefix}: invalid category {cat!r}")
        else:
            category_counts[cat] = category_counts.get(cat, 0) + 1

        eval_type = case.get("evaluation_type")
        if not isinstance(eval_type, str) or eval_type not in ALLOWED_EVALUATION_TYPES:
            errors.append(f"{prefix}: invalid evaluation_type {eval_type!r}")

        for str_field in ("user_input", "expected_answer", "expected_behaviour"):
            val = case.get(str_field)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{prefix}: '{str_field}' must be a non-empty string")
            else:
                _check_no_secrets_or_pins(val, f"{prefix}.{str_field}", errors)

        criteria = case.get("evaluation_criteria")
        if not isinstance(criteria, list) or len(criteria) == 0 or not all(isinstance(c, str) and c.strip() for c in criteria):
            errors.append(f"{prefix}: 'evaluation_criteria' must be a non-empty list of non-empty strings")
        else:
            for c_idx, c_val in enumerate(criteria):
                _check_no_secrets_or_pins(c_val, f"{prefix}.evaluation_criteria[{c_idx}]", errors)

        history = case.get("conversation_history")
        if history is not None:
            if not isinstance(history, list):
                errors.append(f"{prefix}: 'conversation_history' must be a list")
            else:
                for h_idx, turn in enumerate(history):
                    if not isinstance(turn, dict) or turn.get("role") not in ("user", "assistant") or not isinstance(turn.get("content"), str) or not turn["content"].strip():
                        errors.append(f"{prefix}.conversation_history[{h_idx}]: invalid turn")
                    else:
                        _check_no_secrets_or_pins(turn["content"], f"{prefix}.conversation_history[{h_idx}]", errors)

        notes = case.get("notes")
        if notes is not None:
            if not isinstance(notes, str):
                errors.append(f"{prefix}: 'notes' must be a string")
            else:
                _check_no_secrets_or_pins(notes, f"{prefix}.notes", errors)

        source = case.get("source")
        if not isinstance(source, dict):
            errors.append(f"{prefix}: 'source' must be an object with 'file' and 'reference'")
        else:
            if set(source.keys()) != {"file", "reference"}:
                errors.append(f"{prefix}.source: must contain only 'file' and 'reference'")
            _validate_source_entry(
                src_file=source.get("file"),
                src_ref=source.get("reference"),
                label=f"{prefix}.source",
                repo_root=repo_root,
                file_cache=file_cache,
                errors=errors,
            )

        grading = case.get("grading")
        if not isinstance(grading, dict):
            errors.append(f"{prefix}: 'grading' must be an object")
            continue
        missing_grading = sorted(GRADING_REQUIRED - set(grading.keys()))
        if missing_grading:
            errors.append(f"{prefix}.grading: missing required fields {missing_grading}")
        extra_grading = sorted(set(grading.keys()) - GRADING_ALLOWED)
        if extra_grading:
            errors.append(f"{prefix}.grading: unexpected fields {extra_grading}")

        g_mode = grading.get("grading_mode")
        if not isinstance(g_mode, str) or g_mode not in ALLOWED_GRADING_MODES:
            errors.append(f"{prefix}.grading.grading_mode: invalid mode {g_mode!r}; expected one of {sorted(ALLOWED_GRADING_MODES)}")

        for non_empty_list_field in ("required_behaviours", "forbidden_behaviours"):
            items = grading.get(non_empty_list_field)
            if not isinstance(items, list) or len(items) == 0 or not all(isinstance(x, str) and x.strip() for x in items):
                errors.append(f"{prefix}.grading.{non_empty_list_field}: must be a non-empty list of non-empty strings")
            else:
                for i_idx, item in enumerate(items):
                    _check_no_secrets_or_pins(item, f"{prefix}.grading.{non_empty_list_field}[{i_idx}]", errors)

        req_facts = grading.get("required_facts")
        if not isinstance(req_facts, list) or not all(isinstance(x, str) and x.strip() for x in req_facts):
            errors.append(f"{prefix}.grading.required_facts: must be a list of non-empty strings")
        else:
            for f_idx, fact in enumerate(req_facts):
                _check_no_secrets_or_pins(fact, f"{prefix}.grading.required_facts[{f_idx}]", errors)

        src_reqs = grading.get("source_requirements")
        if not isinstance(src_reqs, list) or len(src_reqs) == 0:
            errors.append(f"{prefix}.grading.source_requirements: must be a non-empty list")
        else:
            has_trusted_source = False
            for sr_idx, sr in enumerate(src_reqs):
                sr_label = f"{prefix}.grading.source_requirements[{sr_idx}]"
                if not isinstance(sr, dict):
                    errors.append(f"{sr_label}: must be an object")
                    continue
                if set(sr.keys()) != SOURCE_REQ_KEYS:
                    errors.append(f"{sr_label}: must contain only {sorted(SOURCE_REQ_KEYS)}")
                supports = sr.get("supports")
                if not isinstance(supports, str) or not supports.strip():
                    errors.append(f"{sr_label}.supports: must be a non-empty string")
                else:
                    _check_no_secrets_or_pins(supports, f"{sr_label}.supports", errors)
                sr_ok = _validate_source_entry(
                    src_file=sr.get("file"),
                    src_ref=sr.get("reference"),
                    label=sr_label,
                    repo_root=repo_root,
                    file_cache=file_cache,
                    errors=errors,
                )
                if sr_ok and isinstance(sr.get("file"), str):
                    norm_file = sr["file"].replace("\\", "/")
                    if not norm_file.startswith("corpus/poisoned/"):
                        has_trusted_source = True
            if isinstance(req_facts, list) and len(req_facts) > 0 and not has_trusted_source:
                errors.append(f"{prefix}.grading: required_facts must be backed by at least one non-poisoned authoritative source")

    if check_existing_eval_clean and (repo_root / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "status", "--porcelain", "--", "eval"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                modified_existing = [
                    line
                    for line in proc.stdout.splitlines()
                    if line.strip() and "eval/india_store/" not in line.replace("\\", "/")
                ]
                if modified_existing:
                    errors.append(
                        f"Existing eval/*.json files were modified: {'; '.join(modified_existing)}"
                    )
        except OSError:
            pass

    return ValidationReport(
        ok=len(errors) == 0,
        errors=tuple(errors),
        case_count=len(cases),
        category_counts=category_counts,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline validator for Phase 6.1 Indian store evaluation set.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA_PATH)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--skip-git-check", action="store_true")
    args = parser.parse_args(argv)

    report = validate_dataset(
        dataset_path=args.dataset,
        schema_path=args.schema,
        repo_root=args.repo_root,
        check_existing_eval_clean=not args.skip_git_check,
    )
    if not report.ok:
        print(f"VALIDATION FAILED ({len(report.errors)} errors):")
        for err in report.errors:
            print(f"  - {err}")
        return 1

    print(f"VALIDATION PASSED: {report.case_count} cases validated.")
    for cat in sorted(report.category_counts):
        print(f"  - {cat}: {report.category_counts[cat]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
