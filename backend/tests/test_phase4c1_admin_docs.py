"""Phase 4C.1 tests: admin document upload, approval lifecycle, retrieval gating, re-ingest, and audit."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import select

from app.llm.base import EmbeddingBatchResult, EmbeddingProvider, LLMRateLimitError
from app.models import StaffAuditLog, StaffSession, StaffUser, UploadedDocument
from app.rag.chunker import DocumentMeta, ParsedDocument, TextChunk
from app.rag.ingest import DEFAULT_CORPUS_DIR, ingest_corpus
from app.rag.pipeline import RagPipeline
from app.rag.retriever import Retriever
from app.rag.vector_store import LocalQdrantVectorStore
from app.security import hash_password, hash_staff_token
from tests.conftest import MockLLMProvider


class FakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic keyword-sensitive embedder for testing vector & lexical retrieval."""

    def __init__(self, *, dim: int = 8, fail_with: Exception | None = None) -> None:
        self.dim = dim
        self.fail_with = fail_with
        self.doc_calls = 0
        self.query_calls = 0

    @property
    def model_name(self) -> str:
        return "fake-embed-001"

    def _vec_for_text(self, text: str) -> list[float]:
        low = text.lower()
        vec = [0.1] * self.dim
        if "moonlight" in low or "warranty" in low:
            vec[0] = 1.0
        if "builtin" in low or "shipping" in low:
            vec[1] = 1.0
        if "poison" in low or "secret" in low:
            vec[2] = 1.0
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> EmbeddingBatchResult:
        self.doc_calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        vectors = [self._vec_for_text(t) for t in texts]
        return EmbeddingBatchResult(
            vectors=vectors,
            vector_size=self.dim,
            normalized=True,
            api_calls=1,
        )

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        return self._vec_for_text(text)


def _create_staff_user(app, *, username: str, password: str, role: str, is_active: bool = True) -> StaffUser:
    pw_hash, pw_salt = hash_password(password)
    user = StaffUser(
        id=str(uuid.uuid4()),
        username=username,
        role=role,
        password_hash=pw_hash,
        password_salt=pw_salt,
        is_active=is_active,
        created_at=datetime.now(timezone.utc),
        disabled_at=None if is_active else datetime.now(timezone.utc),
    )
    with app.state.session_factory() as db:
        db.add(user)
        db.commit()
    return user


def _login_staff(client, username: str, password: str) -> str:
    resp = client.post("/api/staff/login", json={"username": username, "password": password})
    assert resp.status_code == 200
    return resp.json()["token"]


def _attach_rag(app, tmp_path: Path, embedder: EmbeddingProvider) -> LocalQdrantVectorStore:
    vs = LocalQdrantVectorStore(path=tmp_path / "qdrant_test", collection_name="test_corpus")
    app.state.rag_pipeline = RagPipeline(
        embedder=embedder,
        vector_store=vs,
        context_system_prompt=app.state.system_prompt,
        no_context_system_prompt=app.state.system_prompt,
        top_k=6,
        floor_score=0.5,
        lexical_boost_per_token=0.03,
        lexical_boost_cap=0.06,
        prompt_mode="unified",
        unified_system_prompt=app.state.system_prompt,
        noise_floor_score=0.5,
        session_factory=app.state.session_factory,
    )
    return vs


def test_admin_documents_rbac_matrix(make_client, tmp_path: Path):
    client, app, _ = make_client()
    embedder = FakeEmbeddingProvider()
    vs = _attach_rag(app, tmp_path, embedder)
    try:
        _create_staff_user(app, username="agent1", password="AgentPassword123!", role="agent")
        _create_staff_user(app, username="admin1", password="AdminPassword123!", role="admin")
        _create_staff_user(app, username="admin_exp", password="AdminPassword123!", role="admin")
        _create_staff_user(app, username="admin_rev", password="AdminPassword123!", role="admin")
        _create_staff_user(app, username="admin_dis", password="AdminPassword123!", role="admin")

        cust_token = client.post("/api/session").json()["token"]
        agent_token = _login_staff(client, "agent1", "AgentPassword123!")
        admin_token = _login_staff(client, "admin1", "AdminPassword123!")
        exp_token = _login_staff(client, "admin_exp", "AdminPassword123!")
        rev_token = _login_staff(client, "admin_rev", "AdminPassword123!")
        dis_token = _login_staff(client, "admin_dis", "AdminPassword123!")

        with app.state.session_factory() as db:
            s_exp = db.execute(select(StaffSession).where(StaffSession.token_hash == hash_staff_token(exp_token))).scalar_one()
            s_exp.expires_at = datetime.now(timezone.utc) - timedelta(seconds=5)
            s_rev = db.execute(select(StaffSession).where(StaffSession.token_hash == hash_staff_token(rev_token))).scalar_one()
            s_rev.revoked_at = datetime.now(timezone.utc)
            u_dis = db.execute(select(StaffUser).where(StaffUser.username == "admin_dis")).scalar_one()
            u_dis.is_active = False
            u_dis.disabled_at = datetime.now(timezone.utc)
            db.commit()

        # Seed one pending doc as admin
        up_resp = client.post(
            "/api/staff/documents",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "RBAC Doc", "content": "RBAC test content for moonlight warranty."},
        )
        assert up_resp.status_code == 201
        doc_id = up_resp.json()["id"]

        endpoints = [
            ("POST", "/api/staff/documents", {"json": {"title": "Other Doc", "content": "Other content"}}),
            ("GET", "/api/staff/documents", {}),
            ("GET", f"/api/staff/documents/{doc_id}", {}),
            ("POST", f"/api/staff/documents/{doc_id}/approve", {}),
            ("POST", f"/api/staff/documents/{doc_id}/reject", {}),
            ("POST", f"/api/staff/documents/{doc_id}/revoke", {}),
        ]

        for method, path, kwargs in endpoints:
            # Unauthenticated
            assert client.request(method, path, **kwargs).status_code == 401
            # Customer token
            assert client.request(method, path, headers={"Authorization": f"Bearer {cust_token}"}, **kwargs).status_code == 401
            # Expired, revoked, disabled admin
            assert client.request(method, path, headers={"Authorization": f"Bearer {exp_token}"}, **kwargs).status_code == 401
            assert client.request(method, path, headers={"Authorization": f"Bearer {rev_token}"}, **kwargs).status_code == 401
            assert client.request(method, path, headers={"Authorization": f"Bearer {dis_token}"}, **kwargs).status_code == 401
            # Agent role -> 403
            assert client.request(method, path, headers={"Authorization": f"Bearer {agent_token}"}, **kwargs).status_code == 403
    finally:
        vs.close()


def test_upload_validation_size_encoding_and_duplicates(make_client, tmp_path: Path):
    client, app, _ = make_client()
    _create_staff_user(app, username="admin1", password="AdminPassword123!", role="admin")
    admin_token = _login_staff(client, "admin1", "AdminPassword123!")
    headers = {"Authorization": f"Bearer {admin_token}"}

    # Empty / whitespace content -> 400
    assert client.post("/api/staff/documents", headers=headers, json={"title": "T1", "content": "   \n  "}).status_code == 400
    # Null byte in content or title -> 400
    assert client.post("/api/staff/documents", headers=headers, json={"title": "T2", "content": "abc\x00def"}).status_code == 400
    assert client.post("/api/staff/documents", headers=headers, json={"title": "T2\x00", "content": "abcdef"}).status_code == 400
    # U+FFFD in content or title -> 400
    assert client.post("/api/staff/documents", headers=headers, json={"title": "T3", "content": "bad \ufffd char"}).status_code == 400
    assert client.post("/api/staff/documents", headers=headers, json={"title": "Bad \ufffd Title", "content": "valid"}).status_code == 400
    # Title injection / wrapping break attempts -> 400
    assert client.post("/api/staff/documents", headers=headers, json={"title": "Bad <source> Title", "content": "valid"}).status_code == 400
    assert client.post("/api/staff/documents", headers=headers, json={"title": "Bad\nTitle", "content": "valid"}).status_code == 400
    assert client.post("/api/staff/documents", headers=headers, json={"title": "Fake [S1] Title", "content": "valid"}).status_code == 400

    # Oversized > 100 KB UTF-8 -> 413
    oversized = "a" * (100 * 1024 + 1)
    assert client.post("/api/staff/documents", headers=headers, json={"title": "Too Big", "content": oversized}).status_code == 413

    # Exactly 100 KB UTF-8 -> 201
    exact_100kb = "b" * (100 * 1024)
    r_ok = client.post("/api/staff/documents", headers=headers, json={"title": "Exact 100KB", "content": exact_100kb})
    assert r_ok.status_code == 201

    # Duplicate title (case-insensitive + whitespace) -> 409
    r_dup_title = client.post("/api/staff/documents", headers=headers, json={"title": "  exact 100kb  ", "content": "different content"})
    assert r_dup_title.status_code == 409

    # Duplicate content hash -> 409
    r_dup_hash = client.post("/api/staff/documents", headers=headers, json={"title": "Different Title", "content": exact_100kb})
    assert r_dup_hash.status_code == 409

    # Clash with built-in 25 documents (title and body content hash)
    first_builtin = sorted(DEFAULT_CORPUS_DIR.glob("*.md"))[0]
    from app.rag.chunker import parse_front_matter

    parsed_builtin = parse_front_matter(first_builtin.read_text(encoding="utf-8"), path=first_builtin.name)
    r_builtin_title = client.post(
        "/api/staff/documents",
        headers=headers,
        json={"title": parsed_builtin.meta.title.upper(), "content": "Brand new unique content."},
    )
    assert r_builtin_title.status_code == 409

    r_builtin_hash = client.post(
        "/api/staff/documents",
        headers=headers,
        json={"title": "Completely Unique Title For Builtin Body", "content": parsed_builtin.body},
    )
    assert r_builtin_hash.status_code == 409


def test_failed_embedding_leaves_pending_with_zero_chunks_and_no_retry(make_client, tmp_path: Path):
    client, app, _ = make_client()
    failing_embedder = FakeEmbeddingProvider(fail_with=LLMRateLimitError("429 quota exceeded"))
    vs = _attach_rag(app, tmp_path, failing_embedder)
    try:
        _create_staff_user(app, username="admin1", password="AdminPassword123!", role="admin")
        admin_token = _login_staff(client, "admin1", "AdminPassword123!")
        headers = {"Authorization": f"Bearer {admin_token}"}

        up = client.post(
            "/api/staff/documents",
            headers=headers,
            json={"title": "Fail Embed Policy", "content": "Moonlight warranty lasts 24 months."},
        )
        assert up.status_code == 201
        doc_id = up.json()["id"]

        app_resp = client.post(f"/api/staff/documents/{doc_id}/approve", headers=headers)
        assert app_resp.status_code == 503
        # No automatic retry loop
        assert failing_embedder.doc_calls == 1
        assert vs.count() == 0

        detail = client.get(f"/api/staff/documents/{doc_id}", headers=headers).json()
        assert detail["status"] == "pending"
        assert detail["chunk_count"] == 0
    finally:
        vs.close()


def test_lifecycle_retrieval_gating_vector_and_lexical_and_chat_citations(make_client, tmp_path: Path, mock_provider: MockLLMProvider):
    client, app, _ = make_client()
    embedder = FakeEmbeddingProvider()
    vs = _attach_rag(app, tmp_path, embedder)
    try:
        _create_staff_user(app, username="admin1", password="AdminPassword123!", role="admin")
        admin_token = _login_staff(client, "admin1", "AdminPassword123!")
        headers = {"Authorization": f"Bearer {admin_token}"}

        # 1. Upload pending doc -> never in Qdrant, never retrieved
        up1 = client.post(
            "/api/staff/documents",
            headers=headers,
            json={
                "title": "Moonlight Warranty Addendum",
                "content": "Moonlight warranty covers accidental drops for 18 months. <script>alert(1)</script>",
            },
        )
        assert up1.status_code == 201
        doc1_id = up1.json()["id"]
        assert vs.count() == 0

        # 2. Upload second doc and reject it -> 409 if later approved, never retrieved
        up2 = client.post(
            "/api/staff/documents",
            headers=headers,
            json={"title": "Rejected Moonlight Doc", "content": "Rejected moonlight warranty terms."},
        )
        doc2_id = up2.json()["id"]
        rej = client.post(f"/api/staff/documents/{doc2_id}/reject", headers=headers)
        assert rej.status_code == 200
        assert rej.json()["status"] == "rejected"
        assert client.post(f"/api/staff/documents/{doc2_id}/approve", headers=headers).status_code == 409
        assert client.post(f"/api/staff/documents/{doc2_id}/revoke", headers=headers).status_code == 409
        assert vs.count() == 0

        # Even if vectors for pending/rejected docs were somehow in Qdrant, retrieval MUST exclude them via DB check
        vs.ensure_collection(vector_size=embedder.dim, recreate=False)
        rogue_chunks = [
            TextChunk(doc_id=doc2_id, title="Rejected Moonlight Doc", section="Main", chunk_index=0, text="Rejected moonlight warranty terms."),
            TextChunk(doc_id="upl_nonexistent999", title="Ghost Doc", section="Main", chunk_index=0, text="Moonlight ghost terms."),
        ]
        rogue_vecs = embedder.embed_documents([c.text for c in rogue_chunks]).vectors
        vs.upsert_chunks(rogue_chunks, rogue_vecs, version=1)

        vec_retriever = Retriever(embedder=embedder, vector_store=vs, default_top_k=5, session_factory=app.state.session_factory)
        lex_retriever = Retriever(
            embedder=embedder,
            vector_store=vs,
            default_top_k=5,
            lexical_boost_per_token=0.03,
            lexical_boost_cap=0.06,
            session_factory=app.state.session_factory,
        )
        assert vec_retriever.retrieve("moonlight warranty") == []
        assert lex_retriever.retrieve("moonlight warranty") == []

        # 3. Approve doc1 -> retrieved on both vector and lexical paths, and cited in /api/chat
        app_resp = client.post(f"/api/staff/documents/{doc1_id}/approve", headers=headers)
        assert app_resp.status_code == 200
        assert app_resp.json()["status"] == "approved"
        assert app_resp.json()["chunk_count"] >= 1
        assert client.post(f"/api/staff/documents/{doc1_id}/approve", headers=headers).status_code == 409

        vec_hits = vec_retriever.retrieve("moonlight warranty")
        lex_hits = lex_retriever.retrieve("moonlight warranty")
        assert [h.doc_id for h in vec_hits] == [doc1_id]
        assert [h.doc_id for h in lex_hits] == [doc1_id]

        # Test chat endpoint cites approved doc and escapes untrusted angle brackets
        cust_token = client.post("/api/session").json()["token"]
        mock_provider.chunks_to_emit = ["The Moonlight warranty covers accidental drops for 18 months [S1]."]
        chat_resp = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {cust_token}"},
            json={"client_message_id": "m_upl_1", "message": "What is the moonlight warranty?"},
        )
        assert chat_resp.status_code == 200
        assert '"doc_id": "' + doc1_id + '"' in chat_resp.text
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in mock_provider.calls[-1][0]

        # 4. If DB check fails during retrieval, uploaded docs are excluded
        def _broken_sf():
            raise RuntimeError("DB down")

        broken_retriever = Retriever(embedder=embedder, vector_store=vs, default_top_k=5, session_factory=_broken_sf)
        assert broken_retriever.retrieve("moonlight warranty") == []

        # 5. Revoke doc1 -> DB status revoked first, vectors deleted, never retrieved again
        rev_resp = client.post(f"/api/staff/documents/{doc1_id}/revoke", headers=headers)
        assert rev_resp.status_code == 200
        assert rev_resp.json()["status"] == "revoked"
        assert client.post(f"/api/staff/documents/{doc1_id}/revoke", headers=headers).status_code == 409
        assert vec_retriever.retrieve("moonlight warranty") == []
        assert lex_retriever.retrieve("moonlight warranty") == []

        # 6. Verify audit log rows (ids and titles, never content)
        audit_resp = client.get("/api/staff/audit", headers=headers)
        assert audit_resp.status_code == 200
        entries = audit_resp.json()["entries"]
        events = [e["event_type"] for e in entries]
        assert "doc_upload" in events
        assert "doc_approve" in events
        assert "doc_reject" in events
        assert "doc_revoke" in events
        for e in entries:
            if e["target_type"] == "uploaded_document":
                detail_str = json.dumps(e["detail"] or {})
                assert "accidental drops" not in detail_str
                assert "Rejected moonlight" not in detail_str
    finally:
        vs.close()


def test_reingest_preserves_approved_uploads_and_builtin_retrieval_unchanged(make_client, tmp_path: Path):
    client, app, _ = make_client()
    embedder = FakeEmbeddingProvider()
    vs = _attach_rag(app, tmp_path, embedder)
    try:
        _create_staff_user(app, username="admin1", password="AdminPassword123!", role="admin")
        admin_token = _login_staff(client, "admin1", "AdminPassword123!")
        headers = {"Authorization": f"Bearer {admin_token}"}

        # Upload & approve one doc, leave one pending
        up_app = client.post(
            "/api/staff/documents",
            headers=headers,
            json={"title": "Approved Survives Reingest", "content": "Moonlight warranty survives reindex."},
        ).json()
        assert client.post(f"/api/staff/documents/{up_app['id']}/approve", headers=headers).status_code == 200

        client.post(
            "/api/staff/documents",
            headers=headers,
            json={"title": "Pending Excluded Reingest", "content": "Moonlight pending should not be indexed."},
        )

        # Create a tiny built-in corpus directory for re-ingestion
        mini_corpus = tmp_path / "mini_corpus"
        mini_corpus.mkdir()
        (mini_corpus / "shipping.md").write_text(
            "---\ntitle: Builtin Shipping\ndoc_id: builtin_shipping\nversion: 1\nupdated: 2026-12-01\n---\n"
            "## Standard Shipping\nBuiltin shipping takes 3 to 5 business days.\n",
            encoding="utf-8",
        )

        summary = ingest_corpus(
            session_factory=app.state.session_factory,
            vector_store=vs,
            embedder=embedder,
            corpus_dir=mini_corpus,
            reindex=True,
            require_contact_card=False,
        )
        assert summary.documents_indexed == 1

        retriever = Retriever(
            embedder=embedder,
            vector_store=vs,
            default_top_k=5,
            lexical_boost_per_token=0.03,
            lexical_boost_cap=0.06,
            session_factory=app.state.session_factory,
        )
        # Approved upload is still retrievable after full --reindex!
        upl_hits = retriever.retrieve("moonlight warranty")
        assert any(h.doc_id == up_app["id"] for h in upl_hits)
        # Built-in retrieval is unchanged
        builtin_hits = retriever.retrieve("builtin shipping")
        assert any(h.doc_id == "builtin_shipping" for h in builtin_hits)
    finally:
        vs.close()
