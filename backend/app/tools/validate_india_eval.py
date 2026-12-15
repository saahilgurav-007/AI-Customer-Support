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

ALLOWED_EVALUATION_TYPES: frozenset[str] = frozenset({"exact", "semantic", "behavioural"})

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
})
CASE_ALLOWED: frozenset[str] = CASE_REQUIRED | frozenset({"conversation_history", "notes"})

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
            continue
        if set(source.keys()) != {"file", "reference"}:
            errors.append(f"{prefix}.source: must contain only 'file' and 'reference'")
        src_file = source.get("file")
        src_ref = source.get("reference")
        if not isinstance(src_file, str) or not src_file.strip():
            errors.append(f"{prefix}.source.file: must be a non-empty string")
            continue
        if not isinstance(src_ref, str) or not src_ref.strip():
            errors.append(f"{prefix}.source.reference: must be a non-empty string")
            continue

        resolved_src = _resolve_repo_relative(src_file, repo_root)
        if resolved_src is None or not resolved_src.is_file():
            errors.append(f"{prefix}: source file does not exist inside repo: {src_file!r}")
        else:
            if resolved_src not in file_cache:
                file_cache[resolved_src] = resolved_src.read_text(encoding="utf-8")
            if src_ref not in file_cache[resolved_src]:
                errors.append(f"{prefix}: source reference {src_ref!r} not found in {src_file!r}")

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
