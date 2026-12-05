"""Chargement souple de train.jsonl / dev.jsonl / test.

Chaque exemple devient : {"id", "turns": [str], "text": str, "today": "YYYY-MM-DD"|None, "gold": dict|None}
A ADAPTER si les noms de cles reels different (voir la fonction normalize_example).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

DATE_RE = re.compile(r"(20\d{2}-\d{2}-\d{2})")


def _parse_json_blob(s):
    if isinstance(s, dict):
        return s
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", str(s), re.S)
        return json.loads(m.group(0)) if m else None


def _find_today(ex: dict, extra_text: str = "") -> str | None:
    for k in ("today", "date_today", "current_date", "reference_date", "date"):
        if k in ex and ex[k]:
            m = DATE_RE.search(str(ex[k]))
            if m:
                return m.group(1)
    meta = ex.get("meta") or ex.get("metadata") or {}
    if isinstance(meta, dict):
        for k in ("today", "date_today", "current_date"):
            if meta.get(k):
                return DATE_RE.search(str(meta[k])).group(1)
    m = re.search(r"(?:today|aujourd'hui|date)\D{0,20}(20\d{2}-\d{2}-\d{2})", extra_text, re.I)
    if m:
        return m.group(1)
    m = DATE_RE.search(extra_text)
    return m.group(1) if m else None


def normalize_example(ex: dict, i: int) -> dict:
    ex_id = ex.get("id", ex.get("example_id", str(i)))
    gold = None
    system = ""
    turns: list[str] = []
    if "messages" in ex:  # format chat (train)
        for msg in ex["messages"]:
            role, content = msg.get("role"), msg.get("content", "")
            if role == "system":
                system += content + "\n"
            elif role == "user":
                turns += [t for t in str(content).split("\n") if t.strip()]
            elif role == "assistant":
                gold = _parse_json_blob(content)
    else:
        ut = ex.get("user_turns") or ex.get("turns") or ex.get("messages_user") or ex.get("user") or ex.get("text")
        turns = list(ut) if isinstance(ut, list) else [str(ut or "")]
        system = str(ex.get("system", ""))
        g = ex.get("gold") or ex.get("expected") or ex.get("label")
        gold = _parse_json_blob(g) if g is not None else None
    # le "today" peut aussi etre dans le message utilisateur ("[today: 2026-...]")
    today = _find_today(ex, system + "\n" + "\n".join(turns[:1]))
    return {"id": ex_id, "turns": turns, "text": "\n".join(turns), "today": today, "gold": gold,
            "raw": ex}


def load(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                rows.append(normalize_example(json.loads(line), i))
    return rows


def gold_fields(gold: dict | None) -> dict:
    if not gold:
        return {}
    return gold.get("fields", gold) if isinstance(gold, dict) else {}
