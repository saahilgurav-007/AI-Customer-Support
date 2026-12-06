"""List Gemini models supporting generateContent and embedContent using GEMINI_API_KEY from .env."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai


def main() -> int:
    backend_dir = Path(__file__).resolve().parent.parent
    env_path = backend_dir / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    else:
        load_dotenv()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print(
            "ERROR: GEMINI_API_KEY is not set in backend/.env or environment.\n"
            "Create backend/.env from backend/.env.example, set GEMINI_API_KEY, and re-run.\n"
            "Then choose GEMINI_MODEL (prefer a Flash-Lite model).",
            file=sys.stderr,
        )
        return 1

    client = genai.Client(api_key=api_key)
    generate_models: list[str] = []
    embed_models: list[str] = []

    for model in client.models.list():
        actions = getattr(model, "supported_actions", None) or []
        name = getattr(model, "name", "")
        if not name:
            continue
        if "generateContent" in actions:
            generate_models.append(name)
        if "embedContent" in actions:
            embed_models.append(name)

    print("=== Models supporting generateContent ===")
    for name in sorted(generate_models):
        print(f"  {name}")

    print("\n=== Models supporting embedContent ===")
    for name in sorted(embed_models):
        print(f"  {name}")

    print(
        "\nNext step: Choose GEMINI_MODEL from the generateContent list above "
        "(prefer a Flash-Lite model) and set it in backend/.env."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
