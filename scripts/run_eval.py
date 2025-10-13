import argparse
import json
import os
from collections import defaultdict
from common.scoring import compute_accuracy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", help="Path to the predictions.jsonl file", required=True)
    ap.add_argument("--report", help="Path to save evaluation report (JSON)", required=False)
    args = ap.parse_args()

    # Default output: same directory as --pred
    if args.report is None:
        base_dir = os.path.dirname(args.pred)
        args.report = os.path.join(base_dir, "report.json")

    # Read predictions
    rows = []
    with open(args.pred, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[Warning] Skipped invalid JSON line: {e}")

    if not rows:
        print(f"[Error] No valid rows found in {args.pred}")
        return

    # Compute metrics
    metrics = compute_accuracy(rows)

    # Write report
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # Console output
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"✅ Saved report -> {args.report}")


if __name__ == "__main__":
    main()
