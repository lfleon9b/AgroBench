# scripts/run_infer.py
import argparse
import json
import yaml
import os
from tqdm import tqdm

from common.dataset_utils import load_agrobench
from common.io_utils import append_jsonl
from common.prompts import letter_from_text
from common.registry import get_runner

# Register available model runners
import models.gpt.runner          # registers "gpt"
# import models.cogvlm2.runner     # registers "cogvlm2"
import models.gemini.runner   # registers "gemini"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model-config", default="configs/gpt.yaml")
    ap.add_argument("--source", default=None, help="Filter by dataset source (e.g., did, cmn, pid); if omitted, run all.")
    args = ap.parse_args()

    # Load configs
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    with open(args.model_config, "r") as f:
        mcfg = yaml.safe_load(f)

    # Instantiate runner via registry
    Runner = get_runner(mcfg["model_name"])
    if mcfg["model_name"] == "gpt":
        runner = Runner(
            model=mcfg["openai"]["model"],
            temperature=mcfg["openai"]["temperature"],
            max_tokens=mcfg["openai"]["max_tokens"],
            image_detail=mcfg["openai"]["image_detail"],
        )
    elif mcfg["model_name"] == "gemini":
        runner = Runner(
        model=mcfg["gemini"]["model"],
        temperature=mcfg["gemini"]["temperature"],
        max_tokens=mcfg["gemini"]["max_tokens"],
    )
    elif mcfg["model_name"] == "cogvlm2":
        runner = Runner(
            model=mcfg["cogvlm2"]["model"],
            max_new_tokens=mcfg["cogvlm2"]["max_new_tokens"],
            pad_token_id=mcfg["cogvlm2"]["pad_token_id"],
            dtype_auto=mcfg["cogvlm2"]["dtype_auto"],
        )
    else:
        raise ValueError(f"Unknown model_name: {mcfg['model_name']}")

    # Load dataset (iterator)
    rows_iter = list(load_agrobench(cfg["dataset"], cfg["split"], cfg.get("max_items")))

    # Optional filtering by source
    if args.source:
        rows_iter = [r for r in rows_iter if r.get("source") == args.source]
        if not rows_iter:
            print(f"No samples found for source '{args.source}'. Nothing to do.")
            return

    # Prepare output directory: outputs/<model_name>/<source-or-all>/
    subdir = args.source if args.source else "all"
    output_dir = os.path.join(cfg["output_dir"], mcfg["model_name"], subdir)
    os.makedirs(output_dir, exist_ok=True)
    pred_path = os.path.join(output_dir, cfg["pred_filename"])

    # Inference loop
    for row in tqdm(rows_iter, desc=f"inference ({subdir})"):
        image = row[cfg["image_column"]]
        question = row[cfg["question_column"]]
        options = row[cfg["options_column"]]
        gold_text = row[cfg["answer_column"]]

        category = row.get(cfg["category_column"], "unknown")
        crop = row.get("crop", "")
        source = row.get("source", "")
        _id = row.get(cfg["id_column"], None)

        pred_text = runner.predict(question, options, image) or ""
        pred_letter = letter_from_text(pred_text, options)
        gold_letter = letter_from_text(gold_text, options)

        append_jsonl(pred_path, {
            "id": _id,
            "source": source,
            "crop": crop,
            "category": category,
            "question": question,
            "options": options,
            "pred_text": pred_text,
            "pred_letter": pred_letter,
            "gold_text": gold_text,
            "gold_letter": gold_letter,
        })

    print(f"Saved predictions -> {pred_path}")


if __name__ == "__main__":
    main()
