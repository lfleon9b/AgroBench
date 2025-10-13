from datasets import load_dataset
from typing import Iterator, Dict, Any, Optional

def load_agrobench(
    name: str, split: str, max_items: Optional[int] = None
) -> Iterator[Dict[str, Any]]:
    ds = load_dataset(name, split=split)
    if max_items is not None:
        ds = ds.select(range(min(max_items, len(ds))))
    for row in ds:
        yield row
