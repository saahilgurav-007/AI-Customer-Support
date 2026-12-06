"""List Gemini models supporting generateContent and embedContent using GEMINI_API_KEY from config."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from google import genai  # noqa: E402

from app.config import load_gemini_api_key  # noqa: E402


def main() -> int:
    try:
        api_key = load_gemini_api_key()
    except Exception as exc:
        print(
            f"ERROR: {exc}\n"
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
