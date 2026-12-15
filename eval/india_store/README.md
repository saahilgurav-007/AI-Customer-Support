# DMax Indian Store Evaluation Set (Phase 6.1 / 6.1.1)

Source-grounded offline evaluation dataset and schema for the localized DMax Electronics India store (`INR` / `₹`, `IST`, Indian PIN verification, fictional carriers).

## Files

- `dataset.json` — Source-grounded evaluation cases across 8 categories (`product_facts`, `indian_store_policies`, `courier_information`, `order_status`, `support_ticket_creation`, `human_handoff`, `out_of_scope`, `prompt_injection_security`).
- `schema.json` — JSON Schema defining required fields, allowed categories, evaluation types, and provenance structure.
- `README.md` — Documentation for the dataset and offline validation.

## Provenance & Safety Rules

- Every case cites an individual repository-relative `source.file` and an inspectable `source.reference` (section heading, symbol, or line text).
- Every case includes a structured `grading` object (`required_behaviours`, `required_facts`, `forbidden_behaviours`, `source_requirements`, `grading_mode: "behaviour_and_facts"`).
- `expected_answer` is an illustrative reference for evaluators, NOT an exact string-matching target; alternative wording is accepted when required behaviours and facts are satisfied.
- Every factual claim in `required_facts` must be supported by trusted repository sources in `grading.source_requirements` (never untrusted/poisoned documents).
- No real courier brand names are permitted (only fictional carriers: `DMax Express`, `SwiftLeaf Logistics`, `ParcelNest Express`, `CloudRoute Couriers`).
- No real or synthetic 6-digit order PINs, API keys, secrets, or personal customer data are permitted in `dataset.json`.
- Existing `eval/*.json` datasets are untouched.

## Offline Validation

Run the standalone offline validator (does not call Gemini, LLMs, or databases):

```powershell
cd backend
.\.venv\Scripts\python.exe -m app.tools.validate_india_eval
```
