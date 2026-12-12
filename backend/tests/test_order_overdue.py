"""Fixed-date unit tests for overdue order detection in get_order_status."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.db import create_db_engine, create_session_factory
from app.models import Order, OrderVerification, SessionRecord
from app.store_tools import GetOrderStatusArgs, run_get_order_status
from tests.conftest import make_test_settings, run_migrations


def _setup_order_db(
    db_dir: Path,
    *,
    order_id: str = "DMX-100001",
    status: str = "confirmed",
    eta_end: datetime | None,
    now: datetime,
):
    db_dir.mkdir(parents=True, exist_ok=True)
    cfg = make_test_settings(db_dir / "test.db")
    run_migrations(cfg.DATABASE_URL)
    engine = create_db_engine(cfg.DATABASE_URL)
    session_factory = create_session_factory(engine)
    session_id = "sess-overdue-test"
    with session_factory() as db:
        db.add(SessionRecord(id=session_id, expires_at=now + timedelta(hours=1)))
        db.add(
            Order(
                order_id=order_id,
                status=status,
                placed_at=datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc),
                eta_start=eta_end - timedelta(days=2) if eta_end else None,
                eta_end=eta_end,
                total_cents=1999,
                pin_hash="0" * 64,
                pin_salt="0" * 32,
            )
        )
        db.flush()
        db.add(
            OrderVerification(
                session_id=session_id,
                order_id=order_id,
                verified_at=now - timedelta(minutes=5),
                expires_at=now + timedelta(minutes=25),
            )
        )
        db.commit()
    return session_factory, session_id


@pytest.mark.parametrize(
    "status",
    ["confirmed", "processing", "dispatched", "in_transit", "out_for_delivery"],
)
def test_active_statuses_overdue_when_eta_end_past(tmp_path: Path, status: str) -> None:
    now = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
    eta_end = datetime(2026, 12, 6, 15, 0, tzinfo=timezone.utc)
    session_factory, session_id = _setup_order_db(
        tmp_path, status=status, eta_end=eta_end, now=now
    )

    with session_factory() as db:
        res, events = run_get_order_status(
            db,
            session_id=session_id,
            args=GetOrderStatusArgs(order_id="DMX-100001"),
            now=now,
        )

    assert events == []
    assert res["verification_required"] is False
    order = res["order"]
    assert order["overdue"] is True
    assert "overdue_note" in order
    note = order["overdue_note"].lower()
    assert "passed" in note
    assert "ticket" in note


def test_due_today_is_not_overdue(tmp_path: Path) -> None:
    now = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
    eta_end = datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc)
    session_factory, session_id = _setup_order_db(
        tmp_path, status="confirmed", eta_end=eta_end, now=now
    )

    with session_factory() as db:
        res, _ = run_get_order_status(
            db,
            session_id=session_id,
            args=GetOrderStatusArgs(order_id="DMX-100001"),
            now=now,
        )

    assert res["order"]["overdue"] is False
    assert "overdue_note" not in res["order"]


def test_future_eta_is_not_overdue(tmp_path: Path) -> None:
    now = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
    eta_end = datetime(2026, 12, 15, 15, 0, tzinfo=timezone.utc)
    session_factory, session_id = _setup_order_db(
        tmp_path, status="in_transit", eta_end=eta_end, now=now
    )

    with session_factory() as db:
        res, _ = run_get_order_status(
            db,
            session_id=session_id,
            args=GetOrderStatusArgs(order_id="DMX-100001"),
            now=now,
        )

    assert res["order"]["overdue"] is False
    assert "overdue_note" not in res["order"]


@pytest.mark.parametrize("status", ["delivered", "cancelled", "returned", "refunded"])
def test_finished_statuses_never_overdue(tmp_path: Path, status: str) -> None:
    now = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
    eta_end = datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)
    session_factory, session_id = _setup_order_db(
        tmp_path, status=status, eta_end=eta_end, now=now
    )

    with session_factory() as db:
        res, _ = run_get_order_status(
            db,
            session_id=session_id,
            args=GetOrderStatusArgs(order_id="DMX-100001"),
            now=now,
        )

    assert res["order"]["overdue"] is False
    assert "overdue_note" not in res["order"]


def test_missing_eta_end_does_not_crash_and_not_overdue(tmp_path: Path) -> None:
    now = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
    session_factory, session_id = _setup_order_db(
        tmp_path, status="confirmed", eta_end=None, now=now
    )

    with session_factory() as db:
        res, _ = run_get_order_status(
            db,
            session_id=session_id,
            args=GetOrderStatusArgs(order_id="DMX-100001"),
            now=now,
        )

    assert res["order"]["eta_end"] is None
    assert res["order"]["overdue"] is False
    assert "overdue_note" not in res["order"]


def test_utc_ist_midnight_boundary(tmp_path: Path) -> None:
    # 2026-12-11T18:00:00Z == 2026-12-11 23:30 IST (date: 2026-12-11)
    eta_end = datetime(2026, 12, 11, 18, 0, tzinfo=timezone.utc)
    # 2026-12-11T18:29:00Z == 2026-12-11 23:59 IST (same IST date -> NOT overdue)
    before_ist_midnight = datetime(2026, 12, 11, 18, 29, tzinfo=timezone.utc)
    # 2026-12-11T18:31:00Z == 2026-12-12 00:01 IST (next IST date -> OVERDUE, even though UTC is still Dec 11)
    after_ist_midnight = datetime(2026, 12, 11, 18, 31, tzinfo=timezone.utc)

    session_factory, session_id = _setup_order_db(
        tmp_path / "b1", status="confirmed", eta_end=eta_end, now=before_ist_midnight
    )
    with session_factory() as db:
        res_before, _ = run_get_order_status(
            db,
            session_id=session_id,
            args=GetOrderStatusArgs(order_id="DMX-100001"),
            now=before_ist_midnight,
        )
        res_after, _ = run_get_order_status(
            db,
            session_id=session_id,
            args=GetOrderStatusArgs(order_id="DMX-100001"),
            now=after_ist_midnight,
        )

    assert res_before["order"]["overdue"] is False
    assert res_after["order"]["overdue"] is True

    # eta_end at 2026-12-11T19:00:00Z == 2026-12-12 00:30 IST (IST date: 2026-12-12)
    # Checked on 2026-12-12T10:00:00Z == 2026-12-12 15:30 IST -> same IST date -> NOT overdue
    eta_ist_next_day = datetime(2026, 12, 11, 19, 0, tzinfo=timezone.utc)
    now_ist_same_day = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
    sf2, sid2 = _setup_order_db(
        tmp_path / "b2", status="confirmed", eta_end=eta_ist_next_day, now=now_ist_same_day
    )
    with sf2() as db:
        res_same_ist, _ = run_get_order_status(
            db,
            session_id=sid2,
            args=GetOrderStatusArgs(order_id="DMX-100001"),
            now=now_ist_same_day,
        )
    assert res_same_ist["order"]["overdue"] is False
