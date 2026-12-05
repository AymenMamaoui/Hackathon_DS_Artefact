"""Personne A — Extraction par REGEX (aucun LLM ici).

    extract(user_turns, today) -> {"status", "fields", "missing"}

On lit TOUTE la conversation (tous les messages client) à chaque tour.
Règles :
  - la DERNIÈRE valeur mentionnée gagne (autocorrections « la la, ghlett... »)
  - pas d'indice sûr => null (une valeur fausse coûte plus cher qu'une valeur absente)
  - les formats / dates / villes réutilisent les règles de B (agent/validate.py, agent/dates.py)
Le résultat passe ensuite par validate() de B : c'est un BROUILLON.
"""
from __future__ import annotations

import re

from banking_schema import FIELDS, required_fields

from agent.dates import find_date
from agent.validate import clean_city, clean_last4, clean_name, parse_amount, parse_single

# --------------------------------------------------------------- incident_type
# (regex, type). Pour chaque type on retient la position de la DERNIÈRE mention.
_TYPE_RULES = [
    (r"bl[ae]3|بلع|بلعا|aval[ée]e?|swallow|kla(?:ha|t)|شداتها|GAB\s+(?:khda|ched|cheddha)|"
     r"(?:guichet|gab|dab|atm)\W+(?:\w+\W+){0,4}?(?:khda|chd|bl3|كلا|بلع|garda|gard[ée])", "card_swallowed_atm"),
    (r"t?sr[a9]?9|sr9|sar9|tsra9|سرق|تسرق|سرقو|vol[ée]?e?\b|volé|stolen|chefra|cheffar|شفار", "stolen_card"),
    (r"ma\s*drt(?:ha|hach|ihach|ch)?|ma\s*dertch|ما\s*درت|ما\s*درتهاش|op[ée]ration\s+(?:non\s+reconnue|que\s+je)|"
     r"transaction\s+(?:non|inconnue)|non\s+reconnue|pr[ée]l[èe]vement|ma\s*3reft(?:ch|hach)\s+(?:had|hadi)|"
     r"khrjo\s+(?:mn|men)|t9t3o|tqt3o|تقطعو|خرجو\s+من|عملية\s+ما", "unrecognized_transaction"),
    (r"virement|virment|transfert|تحويل|فيرمون|فيرمان|sift\w*\s+(?:l?flous|lflouss)|"
     r"ma\s*wsal(?:ch|ouch|hach)|ما\s*وصل", "failed_transfer"),
    (r"da3[eaiu]?t|ضاع|ضاعت|tl[ae]f|tlfat|tlft|تلف|تلفت|perdu|perte|lost|ta7[e]?t|taht|طاحت|"
     r"ma\s*l9it(?:ha|hach)|ما\s*لقيتهاش|mabqatch\s+3ndi", "lost_card"),
]
_TYPE_RX = [(re.compile(rx, re.IGNORECASE), t) for rx, t in _TYPE_RULES]
_NEGATION = re.compile(r"(?:machi|ماشي|pas|ma\s+kan(?:et|tch)?)\s*$", re.IGNORECASE)


def find_incident_type(text: str):
    best = None  # (position, type)
    for rx, t in _TYPE_RX:
        for m in rx.finditer(text):
            if _NEGATION.search(text[max(0, m.start() - 12):m.start()]):
                continue                     # « machi tsr9at, da3et » -> pas stolen
            if best is None or m.start() > best[0]:
                best = (m.start(), t)
    return best[1] if best else None


# --------------------------------------------------------------- full_name
_NAME_CUE = re.compile(
    r"(?:smiti|smiyti|smitii|ism\s+dyali|ismi|esmi|ana\s+(?:hwa|smiti)?|je\s+m'?appelle|je\s+suis|"
    r"mon\s+nom\s+(?:est|c'est|:)|nom\s*:|name\s*:|سميتي|اسمي|الاسم\s+ديالي|أنا|انا|معاك)\s*[:,]?\s*",
    re.IGNORECASE)
_NAME_STOP = re.compile(
    r"\b(?:w|o|et|cin|tel|t[ée]l|numero|num[ée]ro|numro|raqm|rqm|carte|carta|la|l|dyali|rani|kan|kont|"
    r"lbare7|lyoum|bghit|3endi|3ndi|f|fi|men|mn|ou|à|de|du|et|liya|leya|lia|lya|lik|ليا|حيت|و|رقم|"
    r"ديالي|البطاقة|الكارط|بغيت)\b",
    re.IGNORECASE)
_WORD = re.compile(r"[A-Za-zÀ-ÿ؀-ۿ][A-Za-zÀ-ÿ؀-ۿ'\-]*")


def find_name(text: str):
    found = None
    for m in _NAME_CUE.finditer(text):
        words = []
        for w in _WORD.finditer(text, m.end()):
            gap = text[m.end() if not words else words[-1].end():w.start()]
            if (re.search(r"[\d.,;!?\n،؟]", gap) or _NAME_STOP.fullmatch(w.group())
                    or any(rx.match(w.group()) for rx, _ in _TYPE_RX)):   # « ta7t », « tsr9at »… = verbe
                break
            words.append(w)
            if len(words) == 4:
                break
        name = clean_name(" ".join(w.group() for w in words)) if len(words) >= 2 else None
        if name:
            found = name                     # dernière occurrence valide gagne
    return found


# --------------------------------------------------------------- card_last4
_CARD_CUE = re.compile(
    r"(?:carte|carta|card|bita9a|bitaqa|البطاقة|الكارط|لاكارط|ar9am|chiffres|digits|termin\w*|"
    r"\*{2,}|x{2,}|آخر|lkhrin|akhir|lakhrin)", re.IGNORECASE)
_FOUR = re.compile(r"(?<![\d.,])(\d{4})(?![\d.,]|\s*(?:dh|mad|dirham|درهم|-\d))", re.IGNORECASE)


def find_last4(text: str):
    found = None
    for m in _CARD_CUE.finditer(text):
        window = text[m.start():m.end() + 45]
        for d in _FOUR.finditer(window):
            v = clean_last4(d.group(1))
            if v and not re.fullmatch(r"(19|20)\d\d", v):   # 2026 = une année, pas une carte
                found = v
                break
    full = re.findall(r"(?<!\d)(\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4})(?!\d)", text)
    if full:                                               # numéro complet donné
        found = clean_last4(full[-1]) or found
    return found


# --------------------------------------------------------------- amount_mad
_AMOUNT = re.compile(
    r"(\d[\d\s.,]*\d|\d)\s*(?:dh|dhs|mad|dirhams?|درهم|دراهم|درهم|ريال)\b|"
    r"(?:montant|mablagh|lmablagh|المبلغ|somme)\s*(?:de|dyal|ديال|:|est|howa)?\s*(\d[\d\s.,]*\d|\d)",
    re.IGNORECASE)


def find_amount(text: str):
    vals = []
    for m in _AMOUNT.finditer(text):
        v = parse_amount((m.group(1) or m.group(2) or "").strip())
        if v:
            vals.append(v)
    return vals[-1] if vals else None       # B filtre ensuite les soldes (is_balance)


# --------------------------------------------------------------- city
def find_city(text: str):
    toks = re.split(r"[\s,.;!?،]+", text)
    found = None
    for i, tok in enumerate(toks):
        for cand in (tok, " ".join(toks[i:i + 2])):       # « dar lbida », « الدار البيضاء »
            c = clean_city(cand) if cand else None
            if c:
                found = c
    return found


# --------------------------------------------------------------- hors périmètre
_BANK_WORDS = re.compile(
    r"carte|carta|card|bita9a|بطاقة|الكارط|compte|كونط|virement|تحويل|flous|فلوس|argent|dh\b|درهم|"
    r"gab|guichet|banque|bank|بنك|cin|chikaya|شكاية|réclamation|plainte|transaction|opération",
    re.IGNORECASE)
_GREETING = re.compile(r"^\W*(salam|slm|bonjour|bonsoir|hello|hi|ahlan|السلام|سلام)\b", re.IGNORECASE)


# --------------------------------------------------------------- API
def extract(user_turns, today: str) -> dict:
    turns = [user_turns] if isinstance(user_turns, str) else list(user_turns or [])
    text = "\n".join(turns)
    f = {k: None for k in FIELDS}
    f["incident_type"] = find_incident_type(text)
    f["full_name"] = find_name(text)
    f["cin"] = parse_single("cin", text, today)
    f["phone"] = parse_single("phone", text, today)
    f["card_last4"] = find_last4(text)
    f["amount_mad"] = find_amount(text)
    f["incident_date"] = find_date(text, today)
    f["city"] = find_city(text)

    # ville / date seules ne suffisent pas (« chno l meteo f rabat ? »)
    core = [f[k] for k in ("incident_type", "full_name", "cin", "phone", "card_last4", "amount_mad")]
    if not any(core) and not _BANK_WORDS.search(text) and not (
            _GREETING.search(text) and len(text.split()) <= 4):
        return {"status": "out_of_scope", "fields": {k: None for k in FIELDS}, "missing": []}

    missing = [k for k in required_fields(f["incident_type"]) if f[k] is None]
    return {"status": "complete" if not missing else "needs_clarification",
            "fields": f, "missing": missing}
