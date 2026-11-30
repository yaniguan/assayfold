"""Read and write unified records as JSON Lines."""

import json
from pathlib import Path

from .schema import Record


def write_jsonl(records, path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    recs = records if type(records) is list else list(records)
    with open(path, "w", encoding="utf-8") as f:
        if recs:
            f.write("\n".join(r.model_dump_json(exclude_none=True) for r in recs) + "\n")
    return len(recs)


def read_jsonl(path, as_dict: bool = False):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                yield d if as_dict else Record.model_validate(d)
