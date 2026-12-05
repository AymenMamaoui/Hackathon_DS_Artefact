"""Niveau 1 : produit predictions.jsonl et compare les deux chaines.

    python3 run_dev.py --gold banking_data/dev.jsonl                       # A -> B (validate.postprocess)
    python3 run_dev.py --gold banking_data/dev.jsonl --mode a              # A seul (sa propre validation)
    USE_LLM=1 python3 run_dev.py --gold banking_data/dev.jsonl             # + LLM local (vLLM :8000)
    python3 run_dev.py --gold test.jsonl --out predictions.jsonl           # 16h00 : test cache
puis : python3 banking_data/evaluate.py --gold banking_data/dev.jsonl --pred predictions.jsonl
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (ROOT / "banking_data", Path("/workspace/banking_data")):
    if p.exists():
        sys.path.append(str(p))

from agent.extract import extract, get_extractor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gold", default="banking_data/dev.jsonl", help="fichier d'entree (dev ou test)")
ap.add_argument("--out", default="predictions.jsonl")
ap.add_argument("--mode", choices=["ab", "a"], default="ab", help="ab = A puis validation B ; a = A seul")
ap.add_argument("--workers", type=int, default=16)
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.gold, encoding="utf-8") if l.strip()]
get_extractor()  # entraine / charge les modeles une seule fois
if a.mode == "ab":
    from agent.validate import postprocess


def run(r):
    turns = r.get("user_turns") or [m["content"] for m in r.get("messages", []) if m.get("role") == "user"]
    draft = extract(turns, r["today"])
    pred = postprocess(draft, turns, r["today"]) if a.mode == "ab" else draft
    return {"id": r["id"], "status": pred["status"], "fields": pred["fields"], "missing": pred["missing"]}


t = time.time()
with ThreadPoolExecutor(a.workers) as pool:
    preds = list(pool.map(run, rows))
with open(a.out, "w", encoding="utf-8") as f:
    for p in preds:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
print(f"{len(preds)} predictions -> {a.out} ({time.time() - t:.0f}s, mode {a.mode})")
