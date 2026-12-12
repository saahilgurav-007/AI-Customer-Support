"""Local CLI for managing staff users: python -m app.tools.staff [create|list|disable|enable|reset-password|unlock]."""

from __future__ import annotations

import argparse
import getpass
import sys
import uuid
from datetime import datetime, timezone

from sqlalchemy import delete, or_, select, update

from app.config import get_database_url, get_session_secret
from app.db import create_db_engine, create_session_factory, ensure_database_migrated
from app.logging_config import setup_logging
from app.models import StaffLoginAttempt, StaffSession, StaffUser
from app.security import hash_ip, hash_password

MIN_PASSWORD_LENGTH = 8
_LOCAL_IPS = ("127.0.0.1", "::1", "localhost", "testclient")


def _revoke_user_sessions(db, user_id: str, now: datetime) -> None:
    db.execute(
        update(StaffSession)
        .where(StaffSession.staff_user_id == user_id, StaffSession.revoked_at.is_(None))
        .values(revoked_at=now)
    )


def _prompt_password() -> str:
    pw = getpass.getpass("Password: ")
    if len(pw) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    confirm = getpass.getpass("Confirm password: ")
    if pw != confirm:
        raise ValueError("Passwords do not match.")
    return pw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local CLI for DMax staff accounts.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_create = sub.add_parser("create", help="Create a staff user (prompts for password).")
    p_create.add_argument("--username", required=True, help="Unique staff username.")
    p_create.add_argument("--role", required=True, choices=["agent", "admin"], help="Staff role.")

    sub.add_parser("list", help="List staff users.")

    p_disable = sub.add_parser("disable", help="Disable a staff user and revoke active sessions.")
    p_disable.add_argument("--username", required=True, help="Staff username to disable.")

    p_enable = sub.add_parser("enable", help="Re-enable a disabled staff user.")
    p_enable.add_argument("--username", required=True, help="Staff username to enable.")

    p_reset = sub.add_parser(
        "reset-password",
        help="Reset a staff user's password (prompts with confirmation) and revoke active sessions.",
    )
    p_reset.add_argument("--username", required=True, help="Staff username to reset password for.")

    p_unlock = sub.add_parser(
        "unlock",
        help="Clear failed login attempts for a staff user and local IP.",
    )
    p_unlock.add_argument("--username", required=True, help="Staff username to unlock.")

    args = parser.parse_args(argv)
    setup_logging()
    db_url = get_database_url()
    engine = create_db_engine(db_url)
    ensure_database_migrated(engine, db_url)
    session_factory = create_session_factory(engine)

    try:
        with session_factory() as db:
            if args.cmd == "create":
                username = args.username.strip().lower()
                if not username or len(username) > 64:
                    print("Invalid username (1-64 characters required).", file=sys.stderr)
                    return 1
                existing = db.execute(
                    select(StaffUser).where(StaffUser.username == username)
                ).scalar_one_or_none()
                if existing is not None:
                    print(f"Staff user already exists: {username}", file=sys.stderr)
                    return 1
                try:
                    password = _prompt_password()
                except ValueError as exc:
                    print(str(exc), file=sys.stderr)
                    return 1

                pw_hash, pw_salt = hash_password(password)
                user = StaffUser(
                    id=str(uuid.uuid4()),
                    username=username,
                    role=args.role,
                    password_hash=pw_hash,
                    password_salt=pw_salt,
                    is_active=True,
                    created_at=datetime.now(timezone.utc),
                    disabled_at=None,
                )
                db.add(user)
                db.commit()
                print(f"Created staff user '{user.username}' with role '{user.role}'.")
                return 0

            if args.cmd == "list":
                rows = db.execute(select(StaffUser).order_by(StaffUser.created_at.asc())).scalars().all()
                if not rows:
                    print("No staff users found.")
                    return 0
                for u in rows:
                    state = "active" if u.is_active else "disabled"
                    print(
                        f"{u.username}  role={u.role}  state={state}  created={u.created_at.isoformat()}"
                    )
                return 0

            if args.cmd == "disable":
                username = args.username.strip().lower()
                user = db.execute(
                    select(StaffUser).where(StaffUser.username == username)
                ).scalar_one_or_none()
                if user is None:
                    print(f"Staff user not found: {username}", file=sys.stderr)
                    return 1
                now = datetime.now(timezone.utc)
                user.is_active = False
                user.disabled_at = now
                _revoke_user_sessions(db, user.id, now)
                db.commit()
                print(f"Disabled staff user '{user.username}' and revoked active sessions.")
                return 0

            if args.cmd == "enable":
                username = args.username.strip().lower()
                user = db.execute(
                    select(StaffUser).where(StaffUser.username == username)
                ).scalar_one_or_none()
                if user is None:
                    print(f"Staff user not found: {username}", file=sys.stderr)
                    return 1
                user.is_active = True
                user.disabled_at = None
                db.commit()
                print(f"Enabled staff user '{user.username}'.")
                return 0

            if args.cmd == "reset-password":
                username = args.username.strip().lower()
                user = db.execute(
                    select(StaffUser).where(StaffUser.username == username)
                ).scalar_one_or_none()
                if user is None:
                    print(f"Staff user not found: {username}", file=sys.stderr)
                    return 1
                try:
                    password = _prompt_password()
                except ValueError as exc:
                    print(str(exc), file=sys.stderr)
                    return 1
                pw_hash, pw_salt = hash_password(password)
                now = datetime.now(timezone.utc)
                user.password_hash = pw_hash
                user.password_salt = pw_salt
                _revoke_user_sessions(db, user.id, now)
                db.commit()
                print(f"Reset password for staff user '{user.username}' and revoked active sessions.")
                return 0

            if args.cmd == "unlock":
                username = args.username.strip().lower()
                user = db.execute(
                    select(StaffUser).where(StaffUser.username == username)
                ).scalar_one_or_none()
                if user is None:
                    print(f"Staff user not found: {username}", file=sys.stderr)
                    return 1
                session_secret = get_session_secret()
                condition = StaffLoginAttempt.username == username
                if session_secret:
                    local_hashes = [hash_ip(ip, session_secret) for ip in _LOCAL_IPS]
                    condition = or_(condition, StaffLoginAttempt.ip_hash.in_(local_hashes))
                result = db.execute(
                    delete(StaffLoginAttempt).where(
                        StaffLoginAttempt.success.is_(False),
                        condition,
                    )
                )
                db.commit()
                cleared = result.rowcount or 0
                print(f"Unlocked staff user '{user.username}' (cleared {cleared} failed login attempt(s)).")
                return 0
    finally:
        engine.dispose()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())