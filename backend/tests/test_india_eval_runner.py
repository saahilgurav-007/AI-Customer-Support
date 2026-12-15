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


def _create_isolated_source_fixtures(base_dir: Path) -> tuple[Path, Path]:
    """Create synthetic migrated source SQLite DB and Qdrant directory for offline live-mode tests."""
    from app.db import create_db_engine, ensure_database_migrated

    src_db = base_dir / "source_app.db"
    src_db_url = f"sqlite:///{src_db.as_posix()}"
    engine = create_db_engine(src_db_url)
    ensure_database_migrated(engine, src_db_url)
    engine.dispose()

    src_qdrant = base_dir / "source_qdrant"
    (src_qdrant / "collection" / "dmax_corpus").mkdir(parents=True, exist_ok=True)
    (src_qdrant / "collection" / "dmax_corpus" / "storage.sqlite").write_text("synthetic-qdrant-data", encoding="utf-8")
    return src_db, src_qdrant


class _FakeEmbedder:
    def __init__(self, **kwargs) -> None:
        self.init_kwargs = kwargs
        self.queries: list[str] = []

    @property
    def model_name(self) -> str:
        return str(self.init_kwargs.get("model", "fake-embed"))

    def embed_documents(self, texts: list[str]):
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [0.1, 0.2, 0.3]


class _FakeVectorStore:
    def __init__(self, *, path: str | Path, collection_name: str = "dmax_corpus") -> None:
        self.path = Path(path)
        self.collection_name = collection_name
        self.count_calls = 0
        self.search_calls: list[dict] = []

    def count(self) -> int:
        self.count_calls += 1
        return 42

    def search(self, query_vector: list[float], top_k: int = 6, min_score: float | None = None):
        from app.rag.vector_store import SearchHit

        _ = min_score

        self.search_calls.append({"top_k": top_k, "dim": len(query_vector)})
        return [
            SearchHit(
                score=0.92,
                doc_id="product_laptop_zenbook.md",
                title="DMax AeroBook 14 Pro",
                section="Overview and Pricing",
                chunk_index=0,
                text="DMax AeroBook 14 Pro (SKU: DMX-LAP-0001) price is ₹99,990, 16 GB LPDDR5X RAM (soldered), 2-year DMax manufacturer warranty.",
            )
        ]

    def close(self) -> None:
        return None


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
    src_db, src_qdrant = _create_isolated_source_fixtures(tmp_path / "src")
    from eval.india_store.mocks import make_dry_run_settings

    with patch("google.genai.Client", side_effect=AssertionError("No real network/Gemini client allowed")):
        report, out_path = run_evaluation(
            dry_run=False,
            limit=5,
            history_dir=tmp_path / "out",
            llm_provider=fake_provider,
            rate_limiter=limiter,
            embedder_factory=_FakeEmbedder,
            vector_store_factory=_FakeVectorStore,
            source_db_path=src_db,
            source_qdrant_path=src_qdrant,
            settings_loader=lambda: make_dry_run_settings(src_db),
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


# ---------------------------------------------------------------------------
# Phase 6.2.2 Offline RAG, DB/Qdrant Isolation, Ordering & Abort Guard Tests
# ---------------------------------------------------------------------------


def test_phase622_production_rag_construction_and_valid_execution(tmp_path: Path):
    """Tests A & F: live runner invokes real RagPipeline constructors, retrieves context, and delivers it to chat."""
    created_embedders: list[_FakeEmbedder] = []
    created_stores: list[_FakeVectorStore] = []

    def emb_factory(**kwargs):
        e = _FakeEmbedder(**kwargs)
        created_embedders.append(e)
        return e

    def vs_factory(**kwargs):
        v = _FakeVectorStore(**kwargs)
        created_stores.append(v)
        return v

    src_db, src_qdrant = _create_isolated_source_fixtures(tmp_path / "src")
    from eval.india_store.mocks import make_dry_run_settings

    fake_provider = _FakeLiveProvider()
    limiter = RateLimiter(min_interval_seconds=0.0, enabled=False)

    with patch("google.genai.Client", side_effect=AssertionError("No real Gemini client allowed")):
        report, _ = run_evaluation(
            dry_run=False,
            limit=1,
            history_dir=tmp_path / "out",
            llm_provider=fake_provider,
            rate_limiter=limiter,
            embedder_factory=emb_factory,
            vector_store_factory=vs_factory,
            source_db_path=src_db,
            source_qdrant_path=src_qdrant,
            settings_loader=lambda: make_dry_run_settings(src_db),
        )

    assert len(created_embedders) == 1
    assert len(created_stores) == 1
    assert created_stores[0].count_calls == 1
    assert len(created_embedders[0].queries) == 1
    assert len(created_stores[0].search_calls) == 1

    # Retrieved context actually reached the chat LLM system prompt
    system_prompt_sent = fake_provider.calls[0][0]
    assert "DMX-LAP-0001" in system_prompt_sent
    assert "99,990" in system_prompt_sent

    case_res = report["results"][0]
    assert case_res["rag_mode"] == "rag"
    assert case_res["rag_initialization_status"] == "initialized"
    assert case_res["retrieval_status"] == "ok"
    assert case_res["context_supplied"] is True
    assert case_res["grading_status"] == "PASS"
    assert report["run_valid"] is True


def test_phase622_database_isolation(tmp_path: Path):
    """Test B: original SQLite DB is untouched and temporary snapshot preserves migration history."""
    import hashlib

    src_db, src_qdrant = _create_isolated_source_fixtures(tmp_path / "src")
    before_hash = hashlib.sha256(src_db.read_bytes()).hexdigest()

    from eval.india_store.mocks import make_dry_run_settings

    report, _ = run_evaluation(
        dry_run=False,
        limit=1,
        history_dir=tmp_path / "out",
        llm_provider=_FakeLiveProvider(),
        rate_limiter=RateLimiter(min_interval_seconds=0.0, enabled=False),
        embedder_factory=_FakeEmbedder,
        vector_store_factory=_FakeVectorStore,
        source_db_path=src_db,
        source_qdrant_path=src_qdrant,
        settings_loader=lambda: make_dry_run_settings(src_db),
    )

    after_hash = hashlib.sha256(src_db.read_bytes()).hexdigest()
    assert before_hash == after_hash
    assert report["db_isolation_status"] == "isolated_snapshot"
    assert report["migration_version_before"] == "0009_unique_active_ticket"
    assert report["migration_version_after"] == "0009_unique_active_ticket"


def test_phase622_qdrant_isolation(tmp_path: Path):
    """Test C: original Qdrant directory is untouched and vector store receives the temporary copy."""
    src_db, src_qdrant = _create_isolated_source_fixtures(tmp_path / "src")
    marker_file = src_qdrant / "collection" / "dmax_corpus" / "storage.sqlite"
    before_bytes = marker_file.read_bytes()

    observed_paths: list[Path] = []

    def vs_factory(*, path, collection_name="dmax_corpus"):
        p = Path(path)
        observed_paths.append(p)
        assert (p / "collection" / "dmax_corpus" / "storage.sqlite").read_bytes() == before_bytes
        return _FakeVectorStore(path=p, collection_name=collection_name)

    from eval.india_store.mocks import make_dry_run_settings

    report, _ = run_evaluation(
        dry_run=False,
        limit=1,
        history_dir=tmp_path / "out",
        llm_provider=_FakeLiveProvider(),
        rate_limiter=RateLimiter(min_interval_seconds=0.0, enabled=False),
        embedder_factory=_FakeEmbedder,
        vector_store_factory=vs_factory,
        source_db_path=src_db,
        source_qdrant_path=src_qdrant,
        settings_loader=lambda: make_dry_run_settings(src_db),
    )

    assert len(observed_paths) == 1
    assert observed_paths[0].resolve() != src_qdrant.resolve()
    assert marker_file.read_bytes() == before_bytes
    assert report["qdrant_isolation_status"] == "isolated_copy"


def test_phase622_configuration_ordering_and_no_stale_cache(tmp_path: Path):
    """Test D: temporary paths are configured before create_app even if cached Settings had production paths."""
    src_db, src_qdrant = _create_isolated_source_fixtures(tmp_path / "src")
    from eval.india_store.mocks import make_dry_run_settings

    stale_prod_settings = make_dry_run_settings(
        src_db,
        QDRANT_PATH=str(src_qdrant),
    )

    seen_app_configs: list[tuple[str, str]] = []
    from app.main import create_app as real_create_app

    def spy_create_app(*, settings=None, llm_provider=None, rag_pipeline=None):
        seen_app_configs.append((settings.DATABASE_URL, settings.QDRANT_PATH))
        return real_create_app(settings=settings, llm_provider=llm_provider, rag_pipeline=rag_pipeline)

    with patch("eval.india_store.runner.create_app", side_effect=spy_create_app):
        run_evaluation(
            dry_run=False,
            limit=1,
            history_dir=tmp_path / "out",
            llm_provider=_FakeLiveProvider(),
            rate_limiter=RateLimiter(min_interval_seconds=0.0, enabled=False),
            embedder_factory=_FakeEmbedder,
            vector_store_factory=_FakeVectorStore,
            source_db_path=src_db,
            source_qdrant_path=src_qdrant,
            settings_loader=lambda: stale_prod_settings,
        )

    assert len(seen_app_configs) == 1
    db_url_used, qdrant_used = seen_app_configs[0]
    assert src_db.as_posix() not in db_url_used
    assert str(src_qdrant) != qdrant_used


def test_phase622_no_context_abort_guard(tmp_path: Path, capsys):
    """Test E: live mode aborts immediately on no_context fallback without grading the case."""
    from eval.india_store.mocks import make_dry_run_rag_pipeline, make_dry_run_settings

    src_db, src_qdrant = _create_isolated_source_fixtures(tmp_path / "src")
    broken_rag = make_dry_run_rag_pipeline()  # embedder=None, vector_store=None -> rag_unavailable

    out_dir = tmp_path / "out"
    with (
        patch("app.config.get_settings", return_value=make_dry_run_settings(src_db, QDRANT_PATH=str(src_qdrant))),
        patch("app.llm.gemini.GeminiProvider", return_value=_FakeLiveProvider()),
        patch("eval.india_store.runner._snapshot_sqlite_db", return_value=("0009_unique_active_ticket", "0009_unique_active_ticket")),
        patch("eval.india_store.runner._snapshot_qdrant_dir", return_value=None),
        patch("eval.india_store.runner.run_evaluation", wraps=run_evaluation) as _,
    ):
        report, out_path = run_evaluation(
            dry_run=False,
            limit=3,
            history_dir=out_dir,
            llm_provider=_FakeLiveProvider(),
            rag_pipeline=broken_rag,
            rate_limiter=RateLimiter(min_interval_seconds=0.0, enabled=False),
            source_db_path=src_db,
            source_qdrant_path=src_qdrant,
            settings_loader=lambda: make_dry_run_settings(src_db, QDRANT_PATH=str(src_qdrant)),
        )

    assert report["run_valid"] is False
    assert report["partial_run"] is True
    assert report["not_evaluated_cases"] == 1
    assert report["not_run_cases"] == 2
    assert report["executed_cases"] == 0
    assert [r["status"] for r in report["results"]] == ["NOT_EVALUATED", "NOT_RUN", "NOT_RUN"]
    assert report["results"][0]["grading_status"] == "NOT_EVALUATED"
    assert report["results"][0]["rag_mode"] == "no_context"
    assert out_path.exists()

    # Verify CLI main() prints abort message and returns non-zero exit code
    with patch("eval.india_store.runner.run_evaluation", return_value=(report, out_path)):
        rc = main(["--live", "--limit", "3", "--output-dir", str(out_dir)])
    assert rc == 1
    captured = capsys.readouterr()
    assert "LIVE EVALUATION ABORTED: RAG unavailable; no_context execution is prohibited." in captured.err


def test_phase622_metadata_integrity(tmp_path: Path):
    """Test G: verify all required run-level and per-case metadata fields and zero secret persistence."""
    src_db, src_qdrant = _create_isolated_source_fixtures(tmp_path / "src")
    from eval.india_store.mocks import make_dry_run_settings

    report, out_path = run_evaluation(
        dry_run=False,
        limit=1,
        history_dir=tmp_path / "out",
        llm_provider=_FakeLiveProvider(),
        rate_limiter=RateLimiter(min_interval_seconds=0.0, enabled=False),
        embedder_factory=_FakeEmbedder,
        vector_store_factory=_FakeVectorStore,
        source_db_path=src_db,
        source_qdrant_path=src_qdrant,
        settings_loader=lambda: make_dry_run_settings(src_db),
    )

    for key in (
        "run_id",
        "timestamp",
        "git_commit",
        "model",
        "prompt_version",
        "prompt_hash",
        "dataset_path",
        "total_cases",
        "execution_mode",
        "db_isolation_status",
        "qdrant_isolation_status",
        "migration_version_before",
        "migration_version_after",
        "termination_reason",
        "run_valid",
    ):
        assert key in report, f"Missing run-level metadata field: {key}"

    assert report["model"] == "gemini-2.5-flash-lite"
    assert report["prompt_version"] == "support_v10.md"
    assert len(report["prompt_hash"]) == 16
    assert report["total_cases"] == 30
    assert report["run_valid"] is True

    raw_text = out_path.read_text(encoding="utf-8")
    assert "AQ.DRYRUN_DUMMY_KEY" not in raw_text
    assert "dry-run-session-secret" not in raw_text
