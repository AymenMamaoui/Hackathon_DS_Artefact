"""Démo live (Niveau 2 + 3) — le jury tape comme un client.

    python3 app.py                 # chaîne complète A -> B -> C
    python3 app.py --today 2026-10-01
    python3 app.py --manual        # teste seulement C : on colle une déclaration JSON
    ATLAS_URL=http://localhost:8000 python3 app.py   # réponses formulées par Atlas-Chat
    python3 app.py --no-atlas      # réponses du code uniquement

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
from agent.actions import act  # noqa: E402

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


def run_full(today: str, use_atlas: bool = True, show_state: bool = True):
    from agent.responder import Agent  # A (regex) -> B (dialogue) -> C (act) -> Atlas (réponse)
    agent = Agent(today=today, use_atlas=use_atlas)
    print(f"{GREY}Atlas : {'ON (' + (agent.responder.url or agent.responder.model) + ')' if agent.responder else 'OFF (réponses du code)'}{END}\n")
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
            agent.reset()
            print(f"{GREY}(nouveau client, base réinitialisée){END}")
            continue
        out = agent.step(msg)
        if show_state:
            s = out["state"]
            known = {k: v for k, v in s["fields"].items() if v is not None}
            print(f"{GREY}  status={s['status']}  missing={s['missing']}  connu={json.dumps(known, ensure_ascii=False)}{END}")
        if out["action"]:
            show_actions(out["action"])
        print(f"{BOLD}agent > {END}{out['reply']}\n")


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
    ap.add_argument("--no-atlas", action="store_true", help="réponses du code, sans Atlas-Chat")
    ap.add_argument("--quiet", action="store_true", help="ne pas afficher l'état JSON à chaque tour")
    args = ap.parse_args()

    if not args.keep_log:
        clean_start()
    print(f"{BOLD}Agent incidents bancaires{END} — today={args.today}  (/new, /log, /quit)\n")

    if args.manual:
        run_manual(args.today)
        return
    try:
        run_full(args.today, use_atlas=not args.no_atlas, show_state=not args.quiet)
    except ImportError as e:
        print(f"{YELLOW}A ou B pas encore prêts ({e}). Passage en mode --manual.{END}")
        run_manual(args.today)


if __name__ == "__main__":
    main()
