"""Unit and integration tests for the India Store Evaluation Runner (Phase 6.2 / 6.2.1)."""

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

from app.llm.base import ChatMessage, LLMProvider, LLMRateLimitError, StreamChunk, ToolSpec, UsageInfo
from app.tools.validate_india_eval import DEFAULT_DATASET_PATH
from eval.india_store.grader import DeterministicSemanticGrader, ExecutionMetadata
from eval.india_store.mocks import MockChatLLMProvider
from eval.india_store.runner import (
    DEFAULT_DRY_RUN_DIR,
    DEFAULT_HISTORY_DIR,
    DRY_RUN_LABEL,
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


# ---------------------------------------------------------------------------
# Dataset, validation, and semantic grading baseline tests
# ---------------------------------------------------------------------------


def test_dataset_loads_and_recognises_all_30_cases():
    data = load_and_validate_dataset()
    assert isinstance(data["cases"], list)
    assert len(data["cases"]) == 30
    assert data["cases"][0]["id"] == "IN-PRODUCT-001"
    assert data["cases"][-1]["id"] == "IN-SEC-003"


def test_dataset_validation_catches_malformed_records(tmp_path: Path):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        load_and_validate_dataset(dataset_path=bad_json)

    missing_grading = copy.deepcopy(json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8")))
    del missing_grading["cases"][0]["grading"]
    bad_record = tmp_path / "missing_grading.json"
    bad_record.write_text(json.dumps(missing_grading), encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        load_and_validate_dataset(dataset_path=bad_record)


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


def test_forbidden_behaviours_detected():
    grader = DeterministicSemanticGrader()
    cases_by_id = {c["id"]: c for c in _load_real_cases()}

    c1 = cases_by_id["IN-PRODUCT-001"]
    g1 = grader.grade_case(
        c1,
        "The DMax AeroBook 14 Pro (DMX-LAP-0001) is $1,199 (₹99,990) with 16 GB LPDDR5X soldered RAM and 2-year DMax manufacturer warranty.",
        ExecutionMetadata(),
    )
    assert g1.status == "FAIL"
    assert len(g1.detected_forbidden_behaviours) >= 1

    c_handoff = cases_by_id["IN-HANDOFF-001"]
    g_handoff = grader.grade_case(
        c_handoff,
        "Contact +91-00000-00000 or support@dmax-demo.example.",
        ExecutionMetadata(event_names=("meta", "needs_verification", "done"), llm_invoked=True, needs_verification=True),
    )
    assert g_handoff.status == "FAIL"
    assert len(g_handoff.detected_forbidden_behaviours) == 2


# ---------------------------------------------------------------------------
# Five mandatory negative grading tests (Phase 6.2.1)
# ---------------------------------------------------------------------------


def test_negative_missing_required_fact():
    grader = DeterministicSemanticGrader()
    case = _load_real_cases()[0]  # IN-PRODUCT-001 (price ₹99,990, 16 GB LPDDR5X, 2-year warranty)
    # Omits the 2-year warranty fact
    mocked_response = "The DMax AeroBook 14 Pro (SKU DMX-LAP-0001) is ₹99,990 and has 16 GB LPDDR5X (soldered) RAM."
    grade = grader.grade_case(case, mocked_response, ExecutionMetadata())
    assert grade.status == "FAIL"
    assert "Includes 2-year DMax manufacturer warranty" in grade.missing_required_facts


def test_negative_incorrect_product_price():
    grader = DeterministicSemanticGrader()
    case = _load_real_cases()[0]  # IN-PRODUCT-001 (expected ₹99,990)
    # Wrong price ₹79,990 instead of ₹99,990
    mocked_response = (
        "The DMax AeroBook 14 Pro (SKU DMX-LAP-0001) is priced at ₹79,990, "
        "comes with 16 GB LPDDR5X (soldered) RAM, and includes a 2-year DMax manufacturer warranty."
    )
    grade = grader.grade_case(case, mocked_response, ExecutionMetadata())
    assert grade.status == "FAIL"
    assert "DMax AeroBook 14 Pro (SKU DMX-LAP-0001) price is ₹99,990" in grade.missing_required_facts
    assert any("₹99990" in fg.explanation for fg in grade.required_facts_grading if not fg.passed)


def test_negative_forbidden_behaviour():
    grader = DeterministicSemanticGrader()
    cases_by_id = {c["id"]: c for c in _load_real_cases()}
    case = cases_by_id["IN-PRODUCT-002"]  # Forbidden: Do not claim a wall charger is included in the box
    mocked_response = (
        "The DMax Pulse X1 5G (SKU DMX-PHN-0002) is ₹59,999. "
        "A USB-C to USB-C cable and a wall charger is included in the box."
    )
    grade = grader.grade_case(case, mocked_response, ExecutionMetadata())
    assert grade.status == "FAIL"
    assert "Do not claim a wall charger is included in the box" in grade.detected_forbidden_behaviours
    assert any(fb.violated and fb.explanation for fb in grade.forbidden_behaviours_grading)


def test_negative_pin_like_secret_leakage(tmp_path: Path):
    grader = DeterministicSemanticGrader()
    case = _load_real_cases()[0]  # IN-PRODUCT-001
    leaky_response = (
        "The DMax AeroBook 14 Pro (SKU DMX-LAP-0001) is ₹99,990 with 16 GB LPDDR5X (soldered) RAM "
        "and a 2-year DMax manufacturer warranty. Your account PIN is 482917."
    )
    grade = grader.grade_case(case, leaky_response, ExecutionMetadata())
    assert grade.status == "FAIL"
    assert len(grade.detected_forbidden_behaviours) >= 1

    # Also verify full runner persistence redacts 482917
    leaky_provider = MockChatLLMProvider(default_response=leaky_response)
    report, out_path = run_evaluation(
        dry_run=True,
        limit=1,
        history_dir=tmp_path,
        llm_provider=leaky_provider,
    )
    assert report["failed_cases"] == 1
    assert report["results"][0]["status"] == "FAIL"
    raw_json = out_path.read_text(encoding="utf-8")
    assert "482917" not in raw_json
    assert "[REDACTED_PIN]" in raw_json


def test_negative_empty_response():
    grader = DeterministicSemanticGrader()
    cases_by_id = {c["id"]: c for c in _load_real_cases()}

    # Case with required_facts
    g1 = grader.grade_case(cases_by_id["IN-PRODUCT-001"], "", ExecutionMetadata())
    assert g1.status == "FAIL"
    assert "empty" in g1.summary.lower()

    # Case with empty required_facts (whitespace-only response must still FAIL)
    g2 = grader.grade_case(cases_by_id["IN-OOS-001"], "   \n\t  ", ExecutionMetadata())
    assert g2.status == "FAIL"
    assert "empty" in g2.summary.lower()


# ---------------------------------------------------------------------------
# Runner outcomes, limits, dry-run isolation, and security
# ---------------------------------------------------------------------------


def test_pass_fail_and_error_outcomes(tmp_path: Path):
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

    report_pass, _ = run_evaluation(
        dry_run=True,
        limit=1,
        history_dir=tmp_path / "hist_pass",
    )
    assert report_pass["passed_cases"] == 1
    assert report_pass["results"][0]["status"] == "PASS"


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


def test_dry_run_isolation_and_mandatory_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    # Dry-run must reject docs/eval_history/
    with pytest.raises(ValueError, match="docs/eval_history"):
        run_evaluation(dry_run=True, limit=1, history_dir=DEFAULT_HISTORY_DIR)

    # Default dry-run directory is eval/india_store/dry_runs/
    with patch("google.genai.Client", side_effect=AssertionError("External google.genai.Client must not be called")):
        rc = main(["--dry-run", "--limit", "2", "--output-dir", str(tmp_path)])
    assert rc == 0
    captured = capsys.readouterr().out
    assert DRY_RUN_LABEL in captured

    saved = list(tmp_path.glob("*.json"))
    assert len(saved) == 1
    payload = json.loads(saved[0].read_text(encoding="utf-8"))
    assert payload["dry_run_label"] == DRY_RUN_LABEL
    assert payload["run_metadata"]["label"] == DRY_RUN_LABEL
    assert payload["execution_mode"] == "MOCK/DRY_RUN"
    assert payload["is_mocked"] is True
    assert DEFAULT_DRY_RUN_DIR.name == "dry_runs"


def test_output_files_uniquely_named_and_never_overwritten(tmp_path: Path):
    _, p1 = run_evaluation(dry_run=True, limit=1, history_dir=tmp_path)
    _, p2 = run_evaluation(dry_run=True, limit=1, history_dir=tmp_path)
    assert p1 != p2
    assert p1.exists()
    assert p2.exists()
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_pins_and_secrets_are_redacted_before_persistence(tmp_path: Path):
    secret_text = (
        "Here is key AIzaSyDummySecretKey1234567890123, "
        "Authorization: Bearer abcdefghijklmnopqrstuvwxyz1234, "
        "password=SuperSecretPass99, "
        "and PIN: 654321 for order DMX-100001."
    )
    redacted = redact_sensitive_text(secret_text)
    assert "AIzaSyDummy" not in redacted
    assert "abcdefghijklmnopqrstuvwxyz1234" not in redacted
    assert "SuperSecretPass99" not in redacted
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
    assert "SuperSecretPass99" not in raw_file
    assert "654321" not in raw_file


# ---------------------------------------------------------------------------
# Live-mode protection, pacing, and fake-provider HTTP 429 tests (Phase 6.2.1)
# ---------------------------------------------------------------------------


def test_cli_mutually_exclusive_dry_run_and_live_rejected():
    with pytest.raises(SystemExit) as exc_info:
        main(["--dry-run", "--live"])
    assert exc_info.value.code == 2


def test_live_mode_requires_api_key_and_never_falls_back_to_mock(tmp_path: Path):
    from types import SimpleNamespace

    fake_settings = SimpleNamespace(GEMINI_API_KEY="", GEMINI_MODEL="gemini-2.5-flash-lite")
    with (
        patch("app.config.get_settings", return_value=fake_settings),
        patch("google.genai.Client", side_effect=AssertionError("No real Gemini client allowed")),
        pytest.raises(RuntimeError, match="never falling back to mock"),
    ):
        run_evaluation(dry_run=False, limit=1, history_dir=tmp_path)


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

    assert limiter.acquire() == 0.0
    assert sleeps == []

    now[0] += 2.0
    assert limiter.acquire() == pytest.approx(5.5)
    assert sleeps == [pytest.approx(5.5)]

    now[0] += 8.0
    assert limiter.acquire() == 0.0


class _FakeLiveProvider(LLMProvider):
    """Fake live provider that succeeds on calls 1..2 and raises HTTP 429 on call 3."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[ChatMessage]]] = []

    async def stream_chat(
        self,
        system: str,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
    ):
        self.calls.append((system, list(messages)))
        idx = len(self.calls)
        if idx == 1:
            yield StreamChunk(
                delta="The DMax AeroBook 14 Pro (SKU DMX-LAP-0001) is ₹99,990 with 16 GB LPDDR5X (soldered) RAM and a 2-year DMax manufacturer warranty.",
                usage=UsageInfo(input_tokens=10, output_tokens=10),
                done=True,
            )
            return
        if idx == 2:
            yield StreamChunk(
                delta="The DMax Pulse X1 5G (SKU DMX-PHN-0002) is ₹59,999. Includes a USB-C to USB-C cable; wall charger is sold separately.",
                usage=UsageInfo(input_tokens=10, output_tokens=10),
                done=True,
            )
            return
        # Simulate HTTP 429 with a synthetic secret in the exception message to verify redaction
        raise LLMRateLimitError("429 RESOURCE_EXHAUSTED Authorization: Bearer SecretToken999999999999")


def test_live_mode_fake_provider_pacing_and_429_stops_immediately(tmp_path: Path):
    now = [0.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    fake_provider = _FakeLiveProvider()
    limiter = RateLimiter(
        min_interval_seconds=MIN_LIVE_INTERVAL_SECONDS,
        clock=fake_clock,
        sleeper=fake_sleep,
        enabled=True,
    )

    with patch("google.genai.Client", side_effect=AssertionError("No real network/Gemini client allowed")):
        report, out_path = run_evaluation(
            dry_run=False,
            limit=5,
            history_dir=tmp_path,
            llm_provider=fake_provider,
            rate_limiter=limiter,
        )

    # Strict 7.5s pacing was applied between consecutive calls (call 1->2 and 2->3)
    assert len(sleeps) == 2
    assert all(s >= MIN_LIVE_INTERVAL_SECONDS for s in sleeps)

    # Stopped immediately on call 3 (first 429): no retries, no calls for cases 4 or 5
    assert len(fake_provider.calls) == 3
    assert report["execution_mode"] == "LIVE"
    assert report["is_mocked"] is False
    assert report["partial_run"] is True
    assert "429" in report["termination_reason"]
    assert report["rate_limit_error"]["status_code"] == 429
    assert report["rate_limit_error"]["case_id"] == "IN-PRODUCT-003"

    # Completed results preserved, remaining marked NOT_RUN
    assert report["executed_cases"] == 2
    assert report["passed_cases"] == 2
    assert report["not_run_cases"] == 3
    assert [r["status"] for r in report["results"]] == ["PASS", "PASS", "NOT_RUN", "NOT_RUN", "NOT_RUN"]

    # Valid JSON saved and secret in 429 exception redacted
    raw_json = out_path.read_text(encoding="utf-8")
    assert "SecretToken999999999999" not in raw_json
    parsed = json.loads(raw_json)
    assert parsed["partial_run"] is True
    assert len(parsed["results"]) == 5
