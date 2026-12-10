"""Versioned prompt loader."""

from __future__ import annotations

from pathlib import Path


def load_contact_card(contact_card_path: Path | None = None) -> str:
    """Load generated contact card markdown, failing loudly if missing."""
    prompts_dir = Path(__file__).resolve().parent.parent / "prompts"
    target = contact_card_path or (prompts_dir / "contact_card.md")
    if not target.exists():
        raise FileNotFoundError(
            f"Contact card missing at '{target}'. Run 'python -m app.rag.ingest' to generate it."
        )
    text = target.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Contact card at '{target}' is empty.")
    return text


def load_system_prompt(
    app_name: str,
    company_name: str,
    canary: str,
    version: str = "support_v3.md",
    *,
    contact_card_path: Path | None = None,
) -> str:
    prompts_dir = Path(__file__).resolve().parent.parent / "prompts"
    template = (prompts_dir / version).read_text(encoding="utf-8")
    if "{{CONTACT_CARD}}" in template:
        contact_card = load_contact_card(contact_card_path)
        template = template.replace("{{CONTACT_CARD}}", contact_card)
    elif (contact_card_path or (prompts_dir / "contact_card.md")).exists():
        contact_card = load_contact_card(contact_card_path)
        template = f"{template.rstrip()}\n\n<contact_card>\n{contact_card}\n</contact_card>\n"
    return (
        template.replace("{{APP_NAME}}", app_name)
        .replace("{{COMPANY_NAME}}", company_name)
        .replace("{{CANARY}}", canary)
    )
