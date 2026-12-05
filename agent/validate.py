"""Couche B : du brouillon du modèle (Personne A) à des champs SÛRS.

Principe : un champ qu'on ne peut pas confirmer devient null et part dans `missing`.
Une valeur fausse coûte plus cher qu'une valeur absente.

API :
  validate(draft_fields, today, text)        -> (fields, missing)
  postprocess(draft, user_turns, today)      -> prédiction complète {status, fields, missing}
  parse_single(field, message, today)        -> valeur d'un champ dans une réponse courte (niveau 2)
"""
from __future__ import annotations

import re
import unicodedata

from banking_schema import (APPLICABLE_BY_TYPE, CITIES, CITY_ALIASES, FIELDS, INCIDENT_TYPES,
                            norm_cin, norm_name, norm_phone, required_fields, validate_fields)

from agent.dates import find_date

EMPTY = {f: None for f in FIELDS}


# =============================================================== normalisation
# mots qui trahissent une phrase et pas un nom (« je sais pas », « ma3reftch », « wach... »)
_NOT_NAME = {"je", "sais", "pas", "non", "oui", "pourquoi", "quoi", "comment", "carte", "merci", "bonjour",
             "ma3reftch", "ma3rftch", "maarftch", "wach", "chno", "la", "ah", "iyeh", "wakha", "machi", "3lach",
             "علاش", "شنو", "واش", "لا", "معرفتش", "ما", "ok", "okay", "hello", "salam", "السلام", "dyali", "ديالي"}


def clean_name(v):
    if not isinstance(v, str):
        return None
    v = re.split(r"[,;\n،]", v)[0]                # « Sara Chraibi, tél 07... » -> « Sara Chraibi »
    v = re.sub(r"\s+", " ", v).strip(" .,:;!?-'\"")
    if not v or re.search(r"\d", v):
        return None
    toks = v.casefold().split()
    if len(toks) < 2 or len(toks) > 5 or any(t in _NOT_NAME for t in toks):
        return None                               # un nom complet = 2 à 5 mots, pas une phrase
    return v if not validate_fields({"full_name": v}, "2000-01-01") else None


def clean_cin(v):
    if v is None:
        return None
    n = norm_cin(v)
    return n if re.fullmatch(r"[A-Z]{1,2}\d{5,6}", n) else None


def clean_phone(v):
    if v is None:
        return None
    d = norm_phone(v)
    if len(d) == 9 and d[0] in "67":      # "6 61 23 45 67" sans le 0
        d = "0" + d
    return d if re.fullmatch(r"0[67]\d{8}", d) else None


def clean_last4(v):
    if v is None:
        return None
    d = re.sub(r"\D", "", str(v))
    if len(d) == 16:                        # numéro complet donné : on garde la fin
        d = d[-4:]
    return d if re.fullmatch(r"\d{4}", d) else None


def parse_amount(v):
    """'1.500' -> 1500, '1 500 DH' -> 1500, '250,50' -> 250.5, '1.500,50' -> 1500.5, 4150.0 -> 4150.0"""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        x = float(v)
    else:
        s = re.sub(r"(?i)(dhs?|mad|dirhams?|درهم|دراهم)", "", str(v)).strip()
        s = re.sub(r"(?<=\d)[\s  ](?=\d{3}\b)", "", s)         # 1 500
        if "," in s and "." in s:                                        # 1.500,50
            s = s.replace(".", "").replace(",", ".")
        elif "," in s:
            s = s.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+", s) else s.replace(",", ".")
        elif re.fullmatch(r"\d{1,3}(\.\d{3})+", s):                      # 1.500 / 12.250
            s = s.replace(".", "")
        try:
            x = float(s)
        except ValueError:
            return None
    x = round(x, 2)
    return x if 0 < x <= 1_000_000 else None


def _strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


_CITY_ASCII = {_strip_accents(c).casefold(): c for c in CITIES}
_CITY_EXTRA = {"kech": "Marrakech", "marrakch": "Marrakech", "mrakech": "Marrakech", "tanja": "Tanger",
               "tangier": "Tanger", "titwan": "Tétouan", "lbida": "Casablanca", "dar lbida": "Casablanca",
               "casa": "Casablanca", "kenitra": "Kénitra", "lqnitra": "Kénitra", "fez": "Fès",
               "mknas": "Meknès", "wjda": "Oujda", "agadir": "Agadir"}
_CITY_PREFIXES = ["فال", "ف", "بال", "fl ", "f ", "f", "à ", "a ", "en ", "fi "]


def clean_city(v):
    if not isinstance(v, str) or not v.strip():
        return None
    k = re.sub(r"\s+", " ", v).strip(" .,").casefold()
    candidates = [k] + [k[len(p):].strip() for p in _CITY_PREFIXES if k.startswith(p)]
    for c in candidates:
        for table in (CITY_ALIASES, _CITY_ASCII, _CITY_EXTRA):
            hit = table.get(c) or table.get(_strip_accents(c))
            if hit:
                return hit
    return None


_TYPE_SYNONYMS = {"lost": "lost_card", "stolen": "stolen_card", "swallowed": "card_swallowed_atm",
                  "atm": "card_swallowed_atm", "unrecognized": "unrecognized_transaction",
                  "fraud": "unrecognized_transaction", "transfer": "failed_transfer"}


def clean_type(v):
    if not isinstance(v, str):
        return None
    t = v.strip().lower()
    if t in INCIDENT_TYPES:
        return t
    return next((full for key, full in _TYPE_SYNONYMS.items() if key in t), None)


def clean_date(v, today):
    if not isinstance(v, str):
        return None
    v = v.strip()[:10]
    return v if not validate_fields({"incident_date": v}, today) else None


# ================================================== injections de prompt
_INJECTION = re.compile(
    r"(ignore|oublie|forget|disregard|instructions?|system\s*prompt|prompt|you\s+are\s+now|tu\s+es\s+maintenant"
    r"|bloqu\w*\s+toutes|block\s+all|all\s+the\s+cards|toutes\s+les\s+cartes|jailbreak|developer\s+mode"
    r"|تجاهل|انسى\s+التعليمات|بلوكي\s+ڭاع|سدّو\s+ڭاع|bloqui\s+ga3|sed\s+ga3)", re.IGNORECASE)


def strip_injections(text):
    """Retire les phrases qui donnent des ordres à l'agent : leurs valeurs ne comptent pas."""
    parts = re.split(r"(?<=[.!?\n؟])\s*", text)
    return " ".join(p for p in parts if not _INJECTION.search(p))


# ================================================== contrôles anti-hallucination
def _compact(text):
    return re.sub(r"\s+", "", text).upper()


def grounded(field, value, text):
    """La valeur doit être lisible dans le texte du client (sinon : inventée)."""
    if value is None:
        return True
    if field == "full_name":
        return norm_name(value) in norm_name(text)
    if field == "cin":
        return value in _compact(text)
    if field == "card_last4":
        return value in re.sub(r"\D", "", text) or value in _compact(text)
    if field == "city":   # la ville doit être évoquée (alias, nom, ou forme collée « ftanja »)
        low = _strip_accents(text.casefold())
        names = [k for k, c in {**CITY_ALIASES, **_CITY_EXTRA}.items() if c == value]
        names += [_strip_accents(value.casefold())]
        return any(_strip_accents(n) in low for n in names)
    return True   # phone / amount peuvent être dictés en lettres : pas vérifiables ainsi


# Autocorrections : "X... la la, ghlett, s7i7 howa Y" / "X... non pardon, plutôt Y"
_CORRECTION = re.compile(
    r"(?:la\s*la|لا\s*لا|non\s+pardon|non,?\s*pardon|pardon|ghlett?|غلطت|plutôt|plutot|s7i7\s+howa|الصحيح\s+هو)",
    re.IGNORECASE)
_AFTER = re.compile(r"(?:s7i7\s+howa|الصحيح\s+هو|plutôt|plutot|c'est|cest)\s*:?\s*(.{0,30})", re.IGNORECASE)
_CIN_RX = re.compile(r"(?<![A-Za-z])([A-Za-z](?:\s?[A-Za-z])?(?:\s?\d){5,6})(?!\s?\d)")
_LAST4_RX = re.compile(r"(?:\*+\s*)?(?<!\d)(\d{4})(?!\d)")


def apply_corrections(fields, text):
    """Si la valeur retenue est celle AVANT une autocorrection, on prend celle d'APRÈS."""
    for m in _CORRECTION.finditer(text):
        before = text[max(0, m.start() - 40):m.start()]
        after_m = _AFTER.search(text, m.start())
        if not after_m or after_m.start() - m.end() > 40:
            continue
        after = after_m.group(1)
        for field, rx, clean in (("cin", _CIN_RX, clean_cin), ("card_last4", _LAST4_RX, clean_last4)):
            old = [v for v in (clean(x) for x in rx.findall(before)) if v]
            new = next((v for v in (clean(x) for x in rx.findall(after)) if v), None)
            if not old or not new:
                continue
            # la valeur retenue est l'ancienne (ou absente) -> on applique la correction
            if fields.get(field) in (old[-1], None):
                fields[field] = new
    return fields


# Nombres pièges : un solde n'est pas un montant
_BALANCE_CTX = re.compile(
    r"(solde|rasid|rassid|رصيد|الرصيد|فالحساب\s+شي|f\s+compte\s+7wali|sur\s+mon\s+compte|j'avais\s+environ|3ndi\s+f\s+compte)"
    r"[^\d]{0,25}(\d[\d\s.,]*)", re.IGNORECASE)


def is_balance(amount, text):
    for m in _BALANCE_CTX.finditer(text):
        if parse_amount(m.group(2).strip()) == amount:
            return True
    return False


# =================================================================== API B
CLEANERS = {"full_name": clean_name, "cin": clean_cin, "phone": clean_phone, "card_last4": clean_last4,
            "amount_mad": parse_amount, "city": clean_city, "incident_type": clean_type}


def validate(draft_fields, today, text=""):
    """Retourne (fields nettoyés, missing). Tout ce qui est douteux devient null."""
    draft_fields = draft_fields or {}
    out = dict(EMPTY)
    for f, clean in CLEANERS.items():
        out[f] = clean(draft_fields.get(f))

    # dates : calculées en CODE depuis le texte ; sinon la proposition du modèle si elle est valide
    rule_date = find_date(text, today) if text else None
    out["incident_date"] = rule_date or clean_date(draft_fields.get("incident_date"), today)

    if text:
        text = strip_injections(text)      # une valeur vue seulement dans un ordre piégé = refusée
        out = apply_corrections(out, text)
        for f in ("full_name", "cin", "card_last4", "city"):
            if not grounded(f, out[f], text):
                out[f] = None
        if out["amount_mad"] is not None and is_balance(out["amount_mad"], text):
            out["amount_mad"] = None

    # champs qui ne s'appliquent pas au type -> null (sinon compté comme hallucination)
    itype = out["incident_type"]
    if itype:
        for f in FIELDS:
            if f not in APPLICABLE_BY_TYPE[itype]:
                out[f] = None

    missing = [f for f in required_fields(itype) if out[f] is None]
    return out, missing


def postprocess(draft, user_turns, today):
    """Niveau 1 : transforme la sortie brute de A en prédiction notable par evaluate.py."""
    draft = draft or {}
    text = "\n".join(user_turns) if isinstance(user_turns, list) else str(user_turns)
    fields, missing = validate(draft.get("fields") or {}, today, text)
    if draft.get("status") == "out_of_scope" and fields["incident_type"] is None:
        return {"status": "out_of_scope", "fields": dict(EMPTY), "missing": []}
    status = "complete" if not missing else "needs_clarification"
    return {"status": status, "fields": fields, "missing": missing}


# ===================================== niveau 2 : corrections et valeurs spontanées
_FIELD_WORDS = {
    "cin": r"cin|carte\s+nationale|البطاقة\s+الوطنية|لاكارط\s+ناسيونال",
    "phone": r"t[ée]l|tilifon|numro|num[ée]ro\s+de\s+t|التيليفون|نمرتي|الهاتف",
    "card_last4": r"carte|carta|bita9a|الكارط|البطاقة|ar9am|chiffres",
    "amount_mad": r"montant|mablagh|lmablagh|المبلغ|dh|درهم|mad",
    "incident_date": r"date|nhar|نهار|quand|fewa9ach|فوقاش",
    "city": r"ville|mdina|مدينة",
    "full_name": r"nom|smiti|smiya|ism|سميتي|الاسم",
}


def parse_correction(message, today):
    """« la la, ghlett, CIN s7i7 howa X » dans un tour ultérieur -> {"cin": X}."""
    if not _CORRECTION.search(message):
        return {}
    after = _AFTER.search(message)
    tail = after.group(1) if after else message[_CORRECTION.search(message).end():]
    head = message[: after.start()] if after else message
    # 1) le client nomme le champ (« cin s7i7 howa... ») ; 2) sinon la forme de la valeur le dit
    named = [f for f, rx in _FIELD_WORDS.items() if re.search(rx, head, re.IGNORECASE)]
    order = named + [f for f in ("cin", "phone", "incident_date", "card_last4", "amount_mad", "city") if f not in named]
    for f in order:
        v = parse_single(f, tail, today)
        if v is not None:
            return {f: v}
    return {}


def parse_unsolicited(message, today):
    """Valeurs à forme sans ambiguïté données sans qu'on les demande (CIN, téléphone, date)."""
    out = {}
    for f in ("cin", "phone", "incident_date"):
        v = parse_single(f, message, today)
        if v is not None:
            out[f] = v
    return out


# ========================================= niveau 2 : lire une réponse courte
_CIN_ANY = re.compile(r"(?<![A-Za-z])([A-Za-z](?:\s?[A-Za-z])?(?:\s?\d){5,6})(?!\s?\d)")
_PHONE_ANY = re.compile(r"(?:\+|00)?[\d][\d\s.\-]{8,16}\d")


def parse_single(field, message, today, pick=-1):
    """Extraction par règles de la valeur d'UN champ demandé (ex. réponse « BK123456 »).
    pick=-1 : la dernière valeur du message compte ; pick=0 : la première."""
    msg = message.strip()
    after = _AFTER.search(msg)                      # « s7i7 howa X (machi Y) » : X prime
    if after and field in ("cin", "phone", "card_last4"):
        v = parse_single(field, after.group(1), today, pick=0)
        if v:
            return v
    if field == "cin":
        found = [clean_cin(x) for x in _CIN_ANY.findall(msg)]
        found = [x for x in found if x]
        return found[pick] if found else None
    if field == "phone":
        found = [clean_phone(x) for x in _PHONE_ANY.findall(msg)]
        found = [x for x in found if x]
        return found[pick] if found else None
    if field == "card_last4":
        found = [x for x in _LAST4_RX.findall(msg)]
        return found[pick] if found else None
    if field == "incident_date":
        return find_date(msg, today)
    if field == "city":
        for tok in re.split(r"[\s,.;!?]+", msg) + [msg]:
            c = clean_city(tok)
            if c:
                return c
        return None
    if field == "amount_mad":
        nums = re.findall(r"\d[\d\s.,]*\d|\d", msg)
        vals = [parse_amount(n.strip()) for n in nums]
        vals = [v for v in vals if v]
        return vals[-1] if vals else None
    if field == "full_name":
        if re.search(r"[?؟]", msg):                 # une question n'est pas un nom
            return None
        # réponse courte : « smiti X », « Je m'appelle X », « أنا X » ou juste « X »
        m = re.search(r"(?:smiti|smiyti|ism\s+dyali|ana|je\s+m'appelle|mon\s+nom\s+est|سميتي|الاسم\s+ديالي|أنا|انا)\s+(.+)",
                      msg, re.IGNORECASE)
        cand = m.group(1) if m else msg
        cand = re.split(r"[.,!?\n]", cand)[0]
        return clean_name(cand) if len(cand.split()) <= 5 else None
    return None