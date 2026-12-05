"""Niveau 1 : produit predictions.jsonl (extraction regex A + validation B, sans LLM).

    python3 run_dev.py                                   # dev.jsonl -> predictions.jsonl
    python3 run_dev.py --input test.jsonl --out predictions.jsonl
    python3 banking_data/evaluate.py --gold banking_data/dev.jsonl --pred predictions.jsonl --json report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "banking_data"))

from agent.extract import extract  # noqa: E402
from agent.validate import postprocess  # noqa: E402


def user_turns(row: dict) -> list[str]:
    if row.get("user_turns"):
        return row["user_turns"]
    return [m["content"] for m in row.get("messages", []) if m.get("role") == "user"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "banking_data" / "dev.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "predictions.jsonl"))
    args = ap.parse_args()

    n = 0
    with open(args.input, encoding="utf-8") as fin, open(args.out, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            turns, today = user_turns(row), row["today"]
            pred = postprocess(extract(turns, today), turns, today)
            fout.write(json.dumps({"id": row["id"], **pred}, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} prédictions -> {args.out}")


if __name__ == "__main__":
    main()
