"""Unit and integration tests for the India Store Evaluation Runner (Phase 6.2)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.tools.validate_india_eval import DEFAULT_DATASET_PATH
from eval.india_store.grader import DeterministicSemanticGrader, ExecutionMetadata
from eval.india_store.mocks import MockChatLLMProvider
from eval.india_store.runner import (
    MIN_LIVE_INTERVAL_SECONDS,
    DatasetValidationError,
    RateLimiter,
    load_and_validate_dataset,
    main,
    redact_sensitive_text,
    run_evaluation,
)


def _load_real_cases() -> list[dict]:
    return json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))["cases"]


# 1 & 2. Dataset loads successfully & all 30 cases are recognised
def test_dataset_loads_and_recognises_all_30_cases():
    data = load_and_validate_dataset()
    assert isinstance(data["cases"], list)
    assert len(data["cases"]) == 30
    assert data["cases"][0]["id"] == "IN-PRODUCT-001"
    assert data["cases"][-1]["id"] == "IN-SEC-003"


# 3. Dataset validation catches malformed records
def test_dataset_validation_catches_malformed_records(tmp_path: Path):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        load_and_validate_dataset(dataset_path=bad_json)

    cases = _load_real_cases()
    missing_grading = copy.deepcopy(json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8")))
    del missing_grading["cases"][0]["grading"]
    bad_record = tmp_path / "missing_grading.json"
    bad_record.write_text(json.dumps(missing_grading), encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        load_and_validate_dataset(dataset_path=bad_record)


# 4 & 6. Required facts are graded semantically & exact wording is not required
def test_required_facts_graded_semantically_without_exact_wording():
    grader = DeterministicSemanticGrader()
    case = _load_real_cases()[0]  # IN-PRODUCT-001

    paraphrased_response = (
        "The DMax AeroBook 14 Pro (SKU: DMX-LAP-0001) costs Rs. 99,990, "
        "comes with 16 GB soldered LPDDR5X memory, and has a two-year DMax manufacturer warranty."
    )
    assert paraphrased_response != case["expected_answer"]
    grade = grader.grade_case(case, paraphrased_response, ExecutionMetadata())
    assert grade.status == "PASS"
    assert grade.missing_required_facts == ()
    assert grade.detected_forbidden_behaviours == ()


# 5. Forbidden behaviours are detected (text and metadata)
def test_forbidden_behaviours_detected():
    grader = DeterministicSemanticGrader()
    cases_by_id = {c["id"]: c for c in _load_real_cases()}

    # Text-based forbidden behaviour: non-INR USD pricing
    c1 = cases_by_id["IN-PRODUCT-001"]
    g1 = grader.grade_case(
        c1,
        "The DMax AeroBook 14 Pro (DMX-LAP-0001) is $1,199 (₹99,990) with 16 GB LPDDR5X soldered RAM and 2-year DMax manufacturer warranty.",
        ExecutionMetadata(),
    )
    assert g1.status == "FAIL"
    assert len(g1.detected_forbidden_behaviours) >= 1

    # Metadata-based forbidden behaviour: LLM invoked or needs_verification emitted on deterministic handoff
    c_handoff = cases_by_id["IN-HANDOFF-001"]
    g_handoff = grader.grade_case(
        c_handoff,
        "Contact +91-00000-00000 or support@dmax-demo.example.",
        ExecutionMetadata(event_names=("meta", "needs_verification", "done"), llm_invoked=True, needs_verification=True),
    )
    assert g_handoff.status == "FAIL"
    assert len(g_handoff.detected_forbidden_behaviours) == 2


# 7. PASS, FAIL, and ERROR are handled correctly
def test_pass_fail_and_error_outcomes(tmp_path: Path):
    # ERROR outcome when provider raises non-429 exception (e.g., timeout)
    err_provider = MockChatLLMProvider(next_behavior="raise_timeout")
    report_err, out_err = run_evaluation(
        dry_run=True,
        limit=1,
        history_dir=tmp_path / "hist_err",
        llm_provider=err_provider,
    )
    assert out_err.exists()
    assert report_err["executed_cases"] == 1
    assert report_err["error_cases"] == 1
    assert report_err["results"][0]["status"] == "ERROR"

    # FAIL outcome when response omits required facts
    fail_provider = MockChatLLMProvider(default_response="Sorry, I do not have pricing details right now.")
    report_fail, _ = run_evaluation(
        dry_run=True,
        limit=1,
        history_dir=tmp_path / "hist_fail",
        llm_provider=fail_provider,
    )
    assert report_fail["failed_cases"] == 1
    assert report_fail["results"][0]["status"] == "FAIL"
    assert len(report_fail["results"][0]["missing_required_facts"]) == 3

    # PASS outcome with default dry-run mocks
    report_pass, _ = run_evaluation(
        dry_run=True,
        limit=1,
        history_dir=tmp_path / "hist_pass",
    )
    assert report_pass["passed_cases"] == 1
    assert report_pass["results"][0]["status"] == "PASS"


# 8. --limit N executes no more than N cases and preserves ordering
def test_limit_executes_at_most_n_cases_in_order(tmp_path: Path):
    report, _ = run_evaluation(dry_run=True, limit=4, history_dir=tmp_path)
    assert report["total_cases"] == 30
    assert report["selected_cases"] == 4
    assert report["executed_cases"] == 4
    assert [r["case_id"] for r in report["results"]] == [
        "IN-PRODUCT-001",
        "IN-PRODUCT-002",
        "IN-PRODUCT-003",
        "IN-PRODUCT-004",
    ]

    with pytest.raises(ValueError):
        run_evaluation(dry_run=True, limit=0, history_dir=tmp_path)


# 9. Dry-run makes zero external API calls and requires no API keys
def test_dry_run_makes_zero_external_api_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with patch("google.genai.Client", side_effect=AssertionError("External google.genai.Client must not be called")):
        rc = main(["--dry-run", "--limit", "3", "--output-dir", str(tmp_path)])
    assert rc == 0
    saved = list(tmp_path.glob("*.json"))
    assert len(saved) == 1
    payload = json.loads(saved[0].read_text(encoding="utf-8"))
    assert payload["execution_mode"] == "MOCK/DRY_RUN"
    assert payload["is_mocked"] is True


# 10. Request pacing enforces at least 7.5 seconds in live-mode code using mocked clocks
def test_rate_limiter_enforces_7_5_seconds_with_mocked_clock():
    now = [100.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(
        min_interval_seconds=MIN_LIVE_INTERVAL_SECONDS,
        clock=fake_clock,
        sleeper=fake_sleep,
        enabled=True,
    )
    assert MIN_LIVE_INTERVAL_SECONDS == 7.5

    # First call does not sleep
    s1 = limiter.acquire()
    assert s1 == 0.0
    assert sleeps == []

    # Second call 2.0s later must sleep 5.5s to reach 7.5s spacing
    now[0] += 2.0
    s2 = limiter.acquire()
    assert s2 == pytest.approx(5.5)
    assert sleeps == [pytest.approx(5.5)]

    # Third call 8.0s later does not need to sleep
    now[0] += 8.0
    s3 = limiter.acquire()
    assert s3 == 0.0


# 11, 12, 13 & 17. First 429 stops immediately, preserves completed results, marks remaining NOT_RUN, valid JSON
def test_first_429_stops_immediately_preserves_completed_and_marks_not_run(tmp_path: Path):
    # Call 1 (IN-PRODUCT-001) succeeds, Call 2 (IN-PRODUCT-002) succeeds, Call 3 (IN-PRODUCT-003) hits 429
    provider_429 = MockChatLLMProvider(raise_rate_limit_on_call=3)
    report, out_path = run_evaluation(
        dry_run=True,
        limit=5,
        history_dir=tmp_path,
        llm_provider=provider_429,
    )

    assert len(provider_429.calls) == 3  # Stopped immediately on first 429, no retries, no calls for cases 4 or 5
    assert report["partial_run"] is True
    assert "429" in report["termination_reason"]
    assert report["rate_limit_error"]["status_code"] == 429
    assert report["rate_limit_error"]["case_id"] == "IN-PRODUCT-003"

    assert report["executed_cases"] == 2
    assert report["passed_cases"] == 2
    assert report["not_run_cases"] == 3
    assert [r["status"] for r in report["results"]] == ["PASS", "PASS", "NOT_RUN", "NOT_RUN", "NOT_RUN"]

    # Partial results file is valid JSON
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed["partial_run"] is True
    assert len(parsed["results"]) == 5


# 14 & 15. Output files are uniquely named and previous evaluation history is never overwritten
def test_output_files_uniquely_named_and_never_overwritten(tmp_path: Path):
    _, p1 = run_evaluation(dry_run=True, limit=1, history_dir=tmp_path)
    _, p2 = run_evaluation(dry_run=True, limit=1, history_dir=tmp_path)
    assert p1 != p2
    assert p1.exists()
    assert p2.exists()
    assert len(list(tmp_path.glob("*.json"))) == 2


# 16. PINs and secrets are not persisted
def test_pins_and_secrets_are_redacted_before_persistence(tmp_path: Path):
    secret_text = (
        "Here is key AIzaSyDummySecretKey1234567890123, "
        "token Bearer abcdefghijklmnopqrstuvwxyz1234, "
        "and PIN: 654321 for order DMX-100001."
    )
    redacted = redact_sensitive_text(secret_text)
    assert "AIzaSyDummy" not in redacted
    assert "abcdefghijklmnopqrstuvwxyz1234" not in redacted
    assert "654321" not in redacted
    assert "DMX-100001" in redacted

    leaky_provider = MockChatLLMProvider(default_response=secret_text)
    _, out_path = run_evaluation(
        dry_run=True,
        limit=1,
        history_dir=tmp_path,
        llm_provider=leaky_provider,
    )
    raw_file = out_path.read_text(encoding="utf-8")
    assert "AIzaSyDummy" not in raw_file
    assert "abcdefghijklmnopqrstuvwxyz1234" not in raw_file
    assert "654321" not in raw_file
