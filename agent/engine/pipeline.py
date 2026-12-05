"""Niveau 1 : une conversation -> fields, status, missing, reply.

Le modele propose, le code decide :
- extracteurs regles + CRF + classifieur
- LLM optionnel pour combler les trous (valeurs re-verifiees contre le texte)
- status / missing toujours calcules par le code
"""
from __future__ import annotations

import re

from agent.engine.extract import FIELDS, TYPES, extract_all_rules, required_fields
from agent.engine.normalize import basic_clean, detect_style, numbers_to_digits
from agent.engine.replies import make_reply

OOS = "out_of_scope"
CITY_SET = {"Casablanca", "Rabat", "Marrakech", "Fès", "Tanger", "Agadir", "Oujda", "Meknès", "Tétouan", "Kénitra"}


# ------------------------------------------------------------------ validateurs
def _digits_in_text(value: str, text: str) -> bool:
    d = re.sub(r"\D", "", str(value))
    norm = re.sub(r"\D", "", numbers_to_digits(text))
    raw = re.sub(r"\D", "", basic_clean(text))
    return bool(d) and (d in norm or d in raw or d[1:] in raw)  # d[1:] : +212 6... -> 06...


def validate(fields: dict, text: str, today: str | None) -> dict:
    out = dict(fields)
    if out.get("cin") is not None:
        c = re.sub(r"[\s.-]", "", str(out["cin"])).upper()
        out["cin"] = c if re.fullmatch(r"[A-Z]{1,2}\d{5,6}", c) and _digits_in_text(c, text) else None
    if out.get("phone") is not None:
        p = re.sub(r"\D", "", str(out["phone"]))
        if p.startswith("212"):
            p = "0" + p[3:]
        out["phone"] = p if re.fullmatch(r"0[67]\d{8}", p) and _digits_in_text(p, text) else None
    if out.get("card_last4") is not None:
        l4 = re.sub(r"\D", "", str(out["card_last4"]))
        out["card_last4"] = l4 if re.fullmatch(r"\d{4}", l4) and _digits_in_text(l4, text) else None
    if out.get("amount_mad") is not None:
        try:
            v = float(str(out["amount_mad"]).replace(" ", "").replace(",", "."))
            out["amount_mad"] = (int(v) if v.is_integer() else round(v, 2)) if 0 < v < 10_000_000 else None
        except ValueError:
            out["amount_mad"] = None
    if out.get("city") not in CITY_SET:
        out["city"] = None
    if out.get("incident_type") not in TYPES:
        out["incident_type"] = None
    if out.get("incident_date") is not None:
        d = str(out["incident_date"])
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d) or (today and d > today):
            out["incident_date"] = None
    if out.get("full_name") is not None:
        n = str(out["full_name"]).strip()
        out["full_name"] = n if n and n in basic_clean(text) and not re.search(r"\d", n) else None
    return out


def finalize(fields: dict, text: str, oos: bool = False) -> dict:
    if oos:
        return {"status": OOS, "fields": {f: None for f in FIELDS}, "missing": [],
                "reply": make_reply(None, detect_style(text), oos=True)}
    req = required_fields(fields.get("incident_type"))
    missing = [f for f in req if fields.get(f) in (None, "")]
    status = "needs_clarification" if missing else "complete"
    return {"status": status, "fields": {f: fields.get(f) for f in FIELDS}, "missing": missing,
            "reply": make_reply(missing[0] if missing else None, detect_style(text))}


# ------------------------------------------------------------------ prediction
class Extractor:
    def __init__(self, models: dict | None = None, llm=None, oos_threshold: float = 0.5,
                 name_conf: float = 0.5, type_conf: float = 0.35, prefer_llm: set | None = None):
        self.models = models or {}
        self.llm = llm  # objet avec .extract(text, today) -> dict, ou None
        self.oos_threshold = oos_threshold
        self.name_conf = name_conf
        self.type_conf = type_conf
        self.prefer_llm = set(prefer_llm or [])  # champs ou le LLM (valide) remplace la regle

    def fields(self, text: str, today: str | None) -> tuple[dict, bool, dict]:
        f = extract_all_rules(text, today)
        info = {}
        clf = self.models.get("clf")
        oos = False
        if clf:
            probs = clf.predict_proba(text)
            info["type_probs"] = probs
            if probs.get(OOS, 0) >= self.oos_threshold:
                oos = True
            else:
                cand = {k: v for k, v in probs.items() if k != OOS}
                best = max(cand, key=cand.get)
                f["incident_type"] = str(best) if cand[best] >= self.type_conf else None
        tagger = self.models.get("names")
        if tagger:
            n = tagger.predict(text, self.name_conf)
            if n:
                f["full_name"] = n
        # le LLM n'est appele que si les regles laissent un champ obligatoire vide (ou si un champ est "prefere")
        need_llm = bool(self.prefer_llm) or any(f.get(k) is None for k in required_fields(f.get("incident_type")))
        info["llm_called"] = False
        if self.llm is not None and not oos and need_llm:
            info["llm_called"] = True
            try:
                g = validate(self.llm.extract(text, today), text, today)
                for k in FIELDS:
                    if g.get(k) is not None and (f.get(k) is None or k in self.prefer_llm):
                        f[k] = g[k]  # le LLM comble les trous (ou remplace si champ prefere)
                    info.setdefault("llm", {})[k] = g.get(k)
            except Exception as e:
                info["llm_error"] = str(e)
        at = self.models.get("amount_types")
        if at and f.get("incident_type") and f["incident_type"] not in at:
            f["amount_mad"] = None  # un montant sur un incident sans montant = solde ou distracteur
        return validate(f, text, today), oos, info

    def predict(self, ex: dict) -> dict:
        f, oos, info = self.fields(ex["text"], ex.get("today"))
        res = finalize(f, ex["text"], oos)
        res["id"] = ex["id"]
        res["_info"] = {"llm": info.get("llm"), "llm_error": info.get("llm_error"), "llm_called": info.get("llm_called")}
        return res
