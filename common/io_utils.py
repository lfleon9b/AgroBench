import os, json
from dataclasses import dataclass

@dataclass
class Paths:
    output_dir: str
    pred_path: str

def ensure_paths(output_dir: str, pred_filename: str) -> Paths:
    os.makedirs(output_dir, exist_ok=True)
    pred_path = os.path.join(output_dir, pred_filename)
    return Paths(output_dir=output_dir, pred_path=pred_path)

def append_jsonl(path: str, obj: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
