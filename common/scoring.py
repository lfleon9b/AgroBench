from collections import defaultdict
from typing import Iterable, Dict, Any

def compute_accuracy(rows: Iterable[Dict[str, Any]]):
    total = 0
    correct = 0
    by_cat_total = defaultdict(int)
    by_cat_correct = defaultdict(int)

    for r in rows:
        total += 1
        cat = r.get("category", "unknown")
        by_cat_total[cat] += 1
        if r.get("pred_letter") == r.get("gold_letter"):
            correct += 1
            by_cat_correct[cat] += 1

    overall = correct / total if total else 0.0
    per_cat = {
        c: (by_cat_correct[c] / by_cat_total[c] if by_cat_total[c] else 0.0)
        for c in by_cat_total
    }
    return {"overall": overall, "per_category": per_cat, "n": total}
