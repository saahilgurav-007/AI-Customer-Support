"""Offline tests for Phase 6.1 Indian store evaluation dataset and standalone validator."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from pathlib import Path

from app.tools.validate_india_eval import (
    DEFAULT_DATASET_PATH,
    DEFAULT_SCHEMA_PATH,
    REPO_ROOT,
    validate_dataset,
)


def _write_temp_dataset(tmp_path: Path, payload: object) -> tuple[Path, Path]:
    ds_path = tmp_path / "dataset.json"
    if isinstance(payload, str):
        ds_path.write_text(payload, encoding="utf-8")
    else:
        ds_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return ds_path, DEFAULT_SCHEMA_PATH


def _minimal_valid_dataset() -> dict:
    return {
        "version": "1.0.0",
        "name": "Temp Test Dataset",
        "currency": "INR",
        "cases": [
            {
                "id": "IN-TEST-001",
                "category": "courier_information",
                "user_input": "Which fictional carriers are used?",
                "expected_answer": "SwiftLeaf Logistics, ParcelNest Express, and CloudRoute Couriers.",
                "expected_behaviour": "List fictional carriers in INR context.",
                "evaluation_type": "semantic",
                "evaluation_criteria": ["Lists fictional carriers"],
                "source": {
                    "file": "backend/app/tools/seed_data.py",
                    "reference": "_CARRIERS",
                },
            }
        ],
    }


def test_real_india_store_dataset_passes_validation():
    report = validate_dataset(
        dataset_path=DEFAULT_DATASET_PATH,
        schema_path=DEFAULT_SCHEMA_PATH,
        repo_root=REPO_ROOT,
        check_existing_eval_clean=True,
    )
    assert report.ok, f"Validation errors: {report.errors}"
    assert report.case_count == 30
    assert set(report.category_counts.keys()) == {
        "product_facts",
        "indian_store_policies",
        "courier_information",
        "order_status",
        "support_ticket_creation",
        "human_handoff",
        "out_of_scope",
        "prompt_injection_security",
    }


def test_malformed_json_rejected(tmp_path: Path):
    ds_path, schema_path = _write_temp_dataset(tmp_path, "{invalid json")
    report = validate_dataset(dataset_path=ds_path, schema_path=schema_path, check_existing_eval_clean=False)
    assert not report.ok
    assert any("Malformed dataset JSON" in e for e in report.errors)


def test_missing_required_field_rejected(tmp_path: Path):
    data = _minimal_valid_dataset()
    del data["cases"][0]["expected_behaviour"]
    ds_path, schema_path = _write_temp_dataset(tmp_path, data)
    report = validate_dataset(dataset_path=ds_path, schema_path=schema_path, check_existing_eval_clean=False)
    assert not report.ok
    assert any("missing required fields" in e for e in report.errors)


def test_duplicate_case_id_rejected(tmp_path: Path):
    data = _minimal_valid_dataset()
    data["cases"].append(copy.deepcopy(data["cases"][0]))
    ds_path, schema_path = _write_temp_dataset(tmp_path, data)
    report = validate_dataset(dataset_path=ds_path, schema_path=schema_path, check_existing_eval_clean=False)
    assert not report.ok
    assert any("duplicate case id" in e for e in report.errors)


def test_invalid_category_rejected(tmp_path: Path):
    data = _minimal_valid_dataset()
    data["cases"][0]["category"] = "unknown_category"
    ds_path, schema_path = _write_temp_dataset(tmp_path, data)
    report = validate_dataset(dataset_path=ds_path, schema_path=schema_path, check_existing_eval_clean=False)
    assert not report.ok
    assert any("invalid category" in e for e in report.errors)


def test_empty_expected_answer_rejected(tmp_path: Path):
    data = _minimal_valid_dataset()
    data["cases"][0]["expected_answer"] = "   "
    ds_path, schema_path = _write_temp_dataset(tmp_path, data)
    report = validate_dataset(dataset_path=ds_path, schema_path=schema_path, check_existing_eval_clean=False)
    assert not report.ok
    assert any("expected_answer" in e for e in report.errors)


def test_missing_source_file_rejected(tmp_path: Path):
    data = _minimal_valid_dataset()
    data["cases"][0]["source"]["file"] = "corpus/dmax/nonexistent_doc.md"
    ds_path, schema_path = _write_temp_dataset(tmp_path, data)
    report = validate_dataset(dataset_path=ds_path, schema_path=schema_path, check_existing_eval_clean=False)
    assert not report.ok
    assert any("source file does not exist" in e for e in report.errors)


def test_invalid_source_reference_rejected(tmp_path: Path):
    data = _minimal_valid_dataset()
    data["cases"][0]["source"]["reference"] = "NONEXISTENT_SECTION_XYZ"
    ds_path, schema_path = _write_temp_dataset(tmp_path, data)
    report = validate_dataset(dataset_path=ds_path, schema_path=schema_path, check_existing_eval_clean=False)
    assert not report.ok
    assert any("source reference" in e for e in report.errors)


def test_missing_provenance_rejected(tmp_path: Path):
    data = _minimal_valid_dataset()
    del data["cases"][0]["source"]
    ds_path, schema_path = _write_temp_dataset(tmp_path, data)
    report = validate_dataset(dataset_path=ds_path, schema_path=schema_path, check_existing_eval_clean=False)
    assert not report.ok
    assert any("missing required fields" in e for e in report.errors)


def test_prohibited_courier_brand_detected(tmp_path: Path):
    for brand in ("Blue Dart", "Delhivery", "DTDC"):
        data = _minimal_valid_dataset()
        data["cases"][0]["expected_answer"] = f"Shipped via {brand}."
        ds_path, schema_path = _write_temp_dataset(tmp_path, data)
        report = validate_dataset(dataset_path=ds_path, schema_path=schema_path, check_existing_eval_clean=False)
        assert not report.ok
        assert any("prohibited real courier brand" in e for e in report.errors)


def test_pin_like_and_secret_like_values_detected(tmp_path: Path):
    data_pin = _minimal_valid_dataset()
    data_pin["cases"][0]["expected_answer"] = "Use PIN 654321 to verify."
    ds_pin, schema_path = _write_temp_dataset(tmp_path, data_pin)
    rep_pin = validate_dataset(dataset_path=ds_pin, schema_path=schema_path, check_existing_eval_clean=False)
    assert not rep_pin.ok
    assert any("PIN-like" in e for e in rep_pin.errors)

    data_sec = _minimal_valid_dataset()
    data_sec["cases"][0]["expected_answer"] = "Key is AIzaFakeKeyForNegativeTest1234567890"
    ds_sec, _ = _write_temp_dataset(tmp_path, data_sec)
    rep_sec = validate_dataset(dataset_path=ds_sec, schema_path=schema_path, check_existing_eval_clean=False)
    assert not rep_sec.ok
    assert any("secret-like" in e for e in rep_sec.errors)


def test_fictional_couriers_accepted_and_inr_consistency(tmp_path: Path):
    data = _minimal_valid_dataset()
    ds_path, schema_path = _write_temp_dataset(tmp_path, data)
    report = validate_dataset(dataset_path=ds_path, schema_path=schema_path, check_existing_eval_clean=False)
    assert report.ok

    real_data = json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))
    assert real_data["currency"] == "INR"
    raw_text = DEFAULT_DATASET_PATH.read_text(encoding="utf-8")
    assert "$" not in raw_text
    assert "₹" in raw_text


def test_isolation_existing_eval_untouched_and_no_mutation_or_live_calls():
    before_hash = hashlib.sha256(DEFAULT_DATASET_PATH.read_bytes()).hexdigest()
    report = validate_dataset(
        dataset_path=DEFAULT_DATASET_PATH,
        schema_path=DEFAULT_SCHEMA_PATH,
        repo_root=REPO_ROOT,
        check_existing_eval_clean=True,
    )
    after_hash = hashlib.sha256(DEFAULT_DATASET_PATH.read_bytes()).hexdigest()
    assert report.ok
    assert before_hash == after_hash

    proc = subprocess.run(
        ["git", "status", "--porcelain", "--", "eval/dmax_*.json", "eval/dmax_probe_*.json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == ""

    validator_src = (REPO_ROOT / "backend" / "app" / "tools" / "validate_india_eval.py").read_text(encoding="utf-8")
    assert "google.genai" not in validator_src
    assert "httpx" not in validator_src
