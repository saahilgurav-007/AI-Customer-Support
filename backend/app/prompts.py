"""Versioned prompt loader."""

from __future__ import annotations

from pathlib import Path


def load_system_prompt(app_name: str, company_name: str, canary: str, version: str = "support_v3.md") -> str:
    prompts_dir = Path(__file__).resolve().parent.parent / "prompts"
    template = (prompts_dir / version).read_text(encoding="utf-8")
    return (
        template.replace("{{APP_NAME}}", app_name)
        .replace("{{COMPANY_NAME}}", company_name)
        .replace("{{CANARY}}", canary)
    )
