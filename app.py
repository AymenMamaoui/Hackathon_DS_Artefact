"""Démo live (Niveau 2 + 3) — le jury tape comme un client.

    python3 app.py                 # chaîne complète A -> B -> C
    python3 app.py --today 2026-10-01
    python3 app.py --manual        # teste seulement C : on colle une déclaration JSON

Commandes : /new (nouveau client + reset), /log (voir actions_log.jsonl), /quit
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "banking_data"))  # en DERNIER : banking_data/agent ne doit pas masquer notre agent/

import bank_tools  # noqa: E402
from agent.actions import act, detect_lang  # noqa: E402

LOG_CANDIDATES = [Path.cwd() / "actions_log.jsonl", ROOT / "actions_log.jsonl",
                  ROOT / "banking_data" / "actions_log.jsonl"]

GREY, GREEN, YELLOW, RED, BOLD, END = "\033[90m", "\033[92m", "\033[93m", "\033[91m", "\033[1m", "\033[0m"


def clean_start():
    """reset() + suppression du log : le jury voit un log propre."""
    bank_tools.reset()
    for p in LOG_CANDIDATES:
        p.unlink(missing_ok=True)


def show_actions(res: dict):
    for a in res["actions"]:
        ok = a["result"].get("ok", a["result"].get("found"))
        color = GREEN if ok else (RED if ok is False else YELLOW)
        print(f"{GREY}  ⚙ {a['tool']}({', '.join(map(repr, a['args']))}){END} "
              f"{color}→ {json.dumps(a['result'], ensure_ascii=False)}{END}")


def show_log():
    for p in LOG_CANDIDATES:
        if p.exists():
            print(f"{GREY}--- {p} ---{END}")
            print(p.read_text(encoding="utf-8") or "(vide)")
            return
    print(f"{GREY}(aucun actions_log.jsonl){END}")


def make_conversation(today: str, last_user: dict, last_result: dict):
    from agent.dialogue import Conversation  # B
    from agent.extract import extract        # A

    def act_fn(declaration, today_):
        # Langue du client = celle de son dernier message
        res = act(declaration, today_, lang=detect_lang(last_user.get("text")))
        last_result["res"] = res
        return res

    return Conversation(extract_fn=extract, today=today, act_fn=act_fn)


def run_full(today: str):
    last_user, last_result = {}, {}
    conv = make_conversation(today, last_user, last_result)
    while True:
        try:
            msg = input(f"{BOLD}client> {END}").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not msg:
            continue
        if msg == "/quit":
            return
        if msg == "/log":
            show_log()
            continue
        if msg == "/new":
            clean_start()
            conv = make_conversation(today, last_user, last_result)
            print(f"{GREY}(nouveau client, base réinitialisée){END}")
            continue
        last_user["text"] = msg
        last_result.clear()
        reply = conv.step(msg)
        if "res" in last_result:
            show_actions(last_result["res"])
        if isinstance(reply, dict):  # selon l'implémentation de B
            reply = reply.get("reply") or reply.get("message")
        print(f"{BOLD}agent > {END}{reply}\n")


def run_manual(today: str):
    print("Colle une déclaration JSON sur une ligne (ex: "
          '{"full_name":"...","cin":"...","phone":"...","incident_type":"lost_card",'
          '"incident_date":"2026-10-01","amount_mad":null,"card_last4":"1234","city":null})')
    while True:
        try:
            line = input(f"{BOLD}declaration> {END}").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if line in ("/quit", ""):
            if line:
                return
            continue
        if line == "/log":
            show_log()
            continue
        if line == "/new":
            clean_start()
            continue
        try:
            decl = json.loads(line)
        except json.JSONDecodeError as e:
            print(f"{RED}JSON invalide : {e}{END}")
            continue
        res = act(decl, today)
        show_actions(res)
        print(f"{BOLD}agent > {END}{res['message']}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--today", default=date.today().isoformat())
    ap.add_argument("--manual", action="store_true", help="tester C seul (sans A/B)")
    ap.add_argument("--keep-log", action="store_true", help="ne pas vider le log au démarrage")
    args = ap.parse_args()

    if not args.keep_log:
        clean_start()
    print(f"{BOLD}Agent incidents bancaires{END} — today={args.today}  (/new, /log, /quit)\n")

    if args.manual:
        run_manual(args.today)
        return
    try:
        run_full(args.today)
    except ImportError as e:
        print(f"{YELLOW}A ou B pas encore prêts ({e}). Passage en mode --manual.{END}")
        run_manual(args.today)


if __name__ == "__main__":
    main()
