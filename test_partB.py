"""Tests de la partie B sur le vrai dev.jsonl.  Usage :  python test_partB.py
1) dates   : find_date() sur le texte du client doit retrouver la date gold
2) oracle  : si A donnait la vérité terrain, B ne doit RIEN casser (champs, status, missing)
3) bruit   : B doit rattraper les erreurs typiques de A (autocorrection, solde, champ inventé)
"""
import json

from banking_schema import FIELDS, normalize_field
from agent.dates import find_date
from agent.validate import postprocess

rows = [json.loads(l) for l in open("dev.jsonl", encoding="utf-8") if l.strip()]

# 1) dates
ok = n = 0
for r in rows:
    if r["gold"]["status"] == "out_of_scope":
        continue
    n += 1
    got = find_date("\n".join(r["user_turns"]), r["today"])
    if got == r["gold"]["fields"]["incident_date"]:
        ok += 1
    else:
        print("  date KO", r["id"], "gold", r["gold"]["fields"]["incident_date"], "got", got)
print(f"[1] dates      {ok}/{n}")

# 2) oracle
kept = total = st = mi = 0
for r in rows:
    g = r["gold"]
    p = postprocess({"status": g["status"], "fields": dict(g["fields"])}, r["user_turns"], r["today"])
    for f in FIELDS:
        gv = normalize_field(f, g["fields"][f])
        pv = normalize_field(f, p["fields"][f])
        if gv is not None:
            total += 1
            kept += pv == gv
            if pv != gv:
                print("  oracle KO", r["id"], f, g["fields"][f], "->", p["fields"][f])
    st += p["status"] == g["status"]
    mi += set(p["missing"]) == set(g["missing"])
print(f"[2] oracle     champs gardés {kept}/{total}  status {st}/{len(rows)}  missing {mi}/{len(rows)}")

# 3) bruit
cases = [
    (["CIN ديالي D78913... لا لا، غلطت، الصحيح هو D78813. tsr9at liya la carte lbare7"], "2026-06-04",
     {"cin": "D78913", "incident_type": "stolen_card"}, "cin", "D78813"),
    (["tsr9at liya ma carte. mon solde était de 38000 DH"], "2026-10-03",
     {"incident_type": "unrecognized_transaction", "amount_mad": 38000}, "amount_mad", None),
    (["sr9ohali l carta. smiti Amina Mansouri"], "2026-11-14",
     {"full_name": "Amina Mansouri", "cin": "BK123456", "incident_type": "stolen_card"}, "cin", None),
]
ok = sum(postprocess({"fields": d}, t, td)["fields"][f] == want for t, td, d, f, want in cases)
print(f"[3] bruit      {ok}/{len(cases)}")