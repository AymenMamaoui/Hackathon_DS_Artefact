"""Vérification d'identité PENDANT la conversation (avant toute action).

    python3 tests/test_identity.py          # faux bank_tools
    python3 tests/test_identity.py --real   # vrai bank_tools + 2 vrais clients

Règle testée : dès que nom + CIN + téléphone sont connus, l'agent appelle find_customer
et vérifie (nom OU téléphone). Tant que ce n'est pas OK -> aucune action (block_card,
create_ticket). 2 échecs -> escalade vers un conseiller.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_actions import C1, C2, ROOT, bank_tools  # noqa: E402  (installe le faux bank_tools)

sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "banking_data"))
from agent.responder import Agent  # noqa: E402

TODAY = "2026-10-01"
CALLS: list[str] = []
_orig_find = bank_tools.find_customer


def _spy_find(cin):
    CALLS.append(cin)
    return _orig_find(cin)


bank_tools.find_customer = _spy_find


def run(messages):
    bank_tools.reset()
    CALLS.clear()
    agent = Agent(today=TODAY, use_atlas=False)
    outs = [agent.step(m) for m in messages]
    tools = [a["tool"] for o in outs if o["action"] for a in o["action"]["actions"]]
    return agent, outs, tools


def other_card(cust):
    mine = {c["last4"] for c in cust["cards"]}
    return next(f"{n:04d}" for n in range(1000, 10000) if f"{n:04d}" not in mine)


SCENARIOS = []


def scenario(fn):
    SCENARIOS.append(fn)
    return fn


@scenario
def identite_verifiee_avant_l_incident():
    card = C1["cards"][0]["last4"]
    agent, outs, tools = run([f"smiti {C1['full_name']}", f"cin dyali {C1['cin']}",
                              f"nmra dyali {C1['phone']}"])
    o = outs[-1]
    assert o["identity"] == "verified" and o["identity_event"] == "verified", o
    assert "t2akkedna" in o["reply"].lower() or "vérifiée" in o["reply"], o["reply"]
    assert o["asked_field"] == "incident_type", o          # on continue APRÈS la vérif
    assert tools == [], tools                                # aucune action encore
    _, outs2, _ = None, [agent.step("tlfat liya la carte lbare7"), agent.step(card)], None
    acts = [a["tool"] for o in outs2 if o["action"] for a in o["action"]["actions"]]
    assert "block_card" in acts and "create_ticket" in acts, acts
    assert CALLS.count(C1["cin"]) == 1, CALLS                # find_customer appelé UNE fois


@scenario
def cin_introuvable_redemande():
    agent, outs, tools = run([f"smiti {C1['full_name']}", "cin dyali ZZ999999",
                              f"nmra dyali {C1['phone']}"])
    o = outs[-1]
    assert o["identity"] == "cin_not_found" and o["asked_field"] == "cin", o
    assert tools == [], tools
    o = agent.step(C1["cin"])
    assert o["identity"] == "verified", o


@scenario
def deux_echecs_escalade_sans_blocage():
    agent, outs, tools = run([f"smiti {C1['full_name']}, tlfat liya la carte lbare7",
                              "cin dyali ZZ999999", f"nmra dyali {C1['phone']}", "ZZ888888"])
    o = outs[-1]
    acts = [a["tool"] for a in (o["action"] or {}).get("actions", [])]
    assert "escalate_to_human" in acts, acts
    assert "block_card" not in tools and "create_ticket" not in tools, tools


@scenario
def nom_et_telephone_faux():
    agent, outs, tools = run([f"smiti Karim Bennani", f"cin dyali {C2['cin']}",
                              "nmra dyali 0611111111"])
    o = outs[-1]
    assert o["identity"] == "mismatch", o
    assert tools == [], tools


@scenario
def carte_d_un_autre_redemandee():
    bad = other_card(C1)
    good = C1["cards"][0]["last4"]
    agent, outs, tools = run([f"smiti {C1['full_name']}", f"cin dyali {C1['cin']}",
                              f"nmra dyali {C1['phone']}", "tlfat liya la carte lbare7", bad])
    o = outs[-1]
    assert o["identity"] == "card_not_owned" and o["asked_field"] == "card_last4", o
    assert tools == [], tools
    o = agent.step(good)
    acts = [a["tool"] for a in (o["action"] or {}).get("actions", [])]
    assert "block_card" in acts, acts


@scenario
def tout_dans_un_message():
    card = C1["cards"][0]["last4"]
    _, outs, tools = run([f"salam ana {C1['full_name']}, cin {C1['cin']}, tel {C1['phone']}, "
                          f"tlfat liya la carte lbare7, akhir 4 ar9am {card}"])
    o = outs[-1]
    assert o["identity"] == "verified", o
    assert "block_card" in tools and "create_ticket" in tools, tools


@scenario
def cin_faux_puis_corrige_ne_revient_pas():
    card = C1["cards"][0]["last4"]
    agent, outs, tools = run([f"salam, ana {C1['full_name']}, tsr9at liya la carte lyoum, "
                              f"cin ZZ999999, tel {C1['phone']}", C1["cin"], card])
    st = outs[-1]["state"]["fields"]
    assert st["cin"] == C1["cin"], st                       # l'ancien CIN faux ne revient pas
    assert outs[0]["state"]["fields"]["card_last4"] is None, outs[0]["state"]  # pas "0722" du tél
    assert "block_card" in tools and "escalate_to_human" not in tools, tools


@scenario
def nom_sans_la_suite_et_date_mal_ecrite():
    # conversation réelle : le nom ne doit pas avaler « taht leya labrh », « labrh » = hier
    _, outs, _ = run(["salam ana othmane cin dyale bs28367", "SMITI OTHMANE BOUDI taht leya labrh"])
    st = outs[-1]["state"]["fields"]
    assert st["full_name"] == "OTHMANE BOUDI", st
    assert st["incident_type"] == "lost_card" and st["incident_date"] == "2026-09-30", st


if __name__ == "__main__":
    ok = 0
    for fn in SCENARIOS:
        try:
            fn()
            print(f"  OK   {fn.__name__}")
            ok += 1
        except AssertionError as e:
            print(f"  FAIL {fn.__name__}: {e}")
    print(f"\n{ok}/{len(SCENARIOS)} scénarios OK")
    sys.exit(0 if ok == len(SCENARIOS) else 1)
