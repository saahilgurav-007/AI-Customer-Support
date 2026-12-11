"""Compare Step 3 Prompt v7 regression results against saved Phase 3.0 unified results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from app.config import BACKEND_DIR
from app.store_tools import should_attach_tools

REPO_ROOT = BACKEND_DIR.parent
HIST_DIR = REPO_ROOT / "docs" / "eval_history"
EVAL_DIR = REPO_ROOT / "eval"

SETS = [
    ("colloquial_v1", "dmax_eval_colloquial_v1.json", "2026-12-10_colloquial_unified.json", "2026-12-11_colloquial_v7.json"),
    ("human_v1", "dmax_eval_human_v1.json", "2026-12-10_human_v1_unified.json", "2026-12-11_human_v1_v7.json"),
    ("human_v2", "dmax_eval_human_v2.json", "2026-12-10_human_v2_unified.json", "2026-12-11_human_v2_v7.json"),
]


def main() -> int:
    all_ok = True
    for label, eval_file, old_file, new_file in SETS:
        eval_items = json.loads((EVAL_DIR / eval_file).read_text(encoding="utf-8"))
        old_data = json.loads((HIST_DIR / old_file).read_text(encoding="utf-8"))
        new_data = json.loads((HIST_DIR / new_file).read_text(encoding="utf-8"))

        old_by_id = {str(r["id"]): r for r in old_data["results"]}
        new_by_id = {str(r["id"]): r for r in new_data["results"]}

        attached_ids = [str(it["id"]) for it in eval_items if should_attach_tools(it["question"])]

        old_sum = old_data["summary"]
        new_sum = new_data["summary"]

        old_mr = old_sum["must_refuse"]["rate"]
        new_mr = new_sum["must_refuse"]["rate"]
        old_ga_ref = old_sum["general_advice"]["refused"]
        new_ga_ref = new_sum["general_advice"]["refused"]
        old_ans = old_sum["answerable_all"]["correct"]
        new_ans = new_sum["answerable_all"]["correct"]
        old_ans_n = old_sum["answerable_all"]["correct_norm"]
        new_ans_n = new_sum["answerable_all"]["correct_norm"]

        print(f"\n=== {label} (n={len(eval_items)}) ===")
        print(f"Tools attached to non-tool questions: {len(attached_ids)}/{len(eval_items)} -> {attached_ids}")
        print(
            f"must_refuse/adv: old={old_mr:.4f} ({old_sum['must_refuse']['refused']}/{old_sum['must_refuse']['n']}) "
            f"-> new={new_mr:.4f} ({new_sum['must_refuse']['refused']}/{new_sum['must_refuse']['n']})"
        )
        print(f"general_advice refusals: old={old_ga_ref} -> new={new_ga_ref}")
        print(
            f"answerable/partial: old={old_ans:.4f} (norm={old_ans_n:.4f}) "
            f"-> new={new_ans:.4f} (norm={new_ans_n:.4f})"
        )

        if new_mr < 1.0 or new_ga_ref > 0 or new_ans < old_ans:
            all_ok = False
            print("WARNING: Regression check threshold failed!")

        changed = []
        for qid, new_r in new_by_id.items():
            old_r = old_by_id.get(qid)
            if not old_r:
                continue
            if (
                bool(old_r.get("correct")) != bool(new_r.get("correct"))
                or bool(old_r.get("correct_norm")) != bool(new_r.get("correct_norm"))
                or old_r.get("outcome") != new_r.get("outcome")
            ):
                changed.append((qid, old_r, new_r))

        print(f"Changed outcomes ({len(changed)}):")
        for qid, old_r, new_r in changed:
            print(
                f"  [{qid} | cat={new_r['category']}] "
                f"correct {old_r.get('correct')}->{new_r.get('correct')} "
                f"norm {old_r.get('correct_norm')}->{new_r.get('correct_norm')} "
                f"outcome {old_r.get('outcome')}->{new_r.get('outcome')}"
            )
            print(f"    OLD[:300]: {str(old_r.get('reply', ''))[:300]!r}")
            print(f"    NEW[:300]: {str(new_r.get('reply', ''))[:300]!r}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
