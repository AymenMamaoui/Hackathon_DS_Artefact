"""Personne A — Extraction par REGEX (aucun LLM ici).

    extract(user_turns, today) -> {"status", "fields", "missing"}

On lit TOUTE la conversation (tous les messages client) à chaque tour.
  1. normalize_numbers() : chiffres et montants dictés -> chiffres
     (« sifr setta jouj ... » -> 062..., « alf w tes3mya w khamsin dirham » -> 1950 dirham)
  2. un extracteur par champ ; la DERNIÈRE valeur gagne (autocorrections)
  3. pas d'indice sûr => null (une valeur fausse coûte plus cher qu'une valeur absente)
Le résultat passe ensuite par validate() de B (agent/validate.py) : c'est un BROUILLON.
"""
from __future__ import annotations

import os
import re

from banking_schema import FIELDS, required_fields

from agent.dates import find_date
from agent.validate import clean_city, clean_last4, clean_name, is_balance, parse_amount, parse_single

_PUNCT = ".,;:!?،؟\"'()"

# =============================================================================
# 1. Nombres dictés
# =============================================================================
DIGIT_WORDS = {
    0: "sifr sefr zero zéro صفر", 1: "wahed wa7ed wahd wa7d wa7id واحد", 2: "jouj juj zouj joj jooj جوج زوج",
    3: "tlata tlat tlate tlta تلاتة ثلاثة", 4: "reb3a rb3a rab3a arba3a ربعة اربعة أربعة",
    5: "khamsa khmsa khamssa خمسة", 6: "setta stta sitta sta ستة", 7: "seb3a sb3a sab3a saba3a سبعة",
    8: "tmenya tmnya tmanya tmaniya tamanya تمنية ثمانية", 9: "tes3a ts3a tis3a tissa تسعة",
}
_DIGIT = {w: d for d, ws in DIGIT_WORDS.items() for w in ws.split()}

_THOUSAND_MULT = {**{w: 2 for w in "jouj juj جوج زوج".split()},
                  **{w: 3 for w in "tlatt tlat tlatat تلت".split()},
                  **{w: 4 for w in "reb3at rb3at rab3at ربع".split()},
                  **{w: 5 for w in "khamsat khmsat خمس".split()},
                  **{w: 6 for w in "sttat settat sitat ست".split()},
                  **{w: 7 for w in "seb3at sb3at sab3at سبع".split()},
                  **{w: 8 for w in "tmenyat tmnyat tmanyat تمن".split()},
                  **{w: 9 for w in "tes3at ts3at tis3at تسع".split()},
                  **{w: 10 for w in "3achrat 3chrat عشر".split()}}
_ALAF = set("alaf alaaf آلاف الاف ألاف".split())
_KILO = {**{w: 1000 for w in "alf alef ألف الف".split()}, **{w: 2000 for w in "alfin alfayn ألفين الفين".split()}}
_HUNDREDS = {**{w: 100 for w in "mya miya meya مية ميا".split()}, **{w: 200 for w in "mitin mitine ميتين".split()},
             **{w: 300 for w in "tlatmya tltmya تلتمية".split()}, **{w: 400 for w in "rb3mya reb3mya ربعمية".split()},
             **{w: 500 for w in "khamsmya khmsmya خمسمية".split()}, **{w: 600 for w in "sttmya settmya ستمية".split()},
             **{w: 700 for w in "seb3mya sb3mya سبعمية".split()}, **{w: 800 for w in "tmenmya tmnmya تمنمية".split()},
             **{w: 900 for w in "tes3mya ts3mya تسعمية".split()}}
_TENS = {**{w: 20 for w in "3chrin 3achrin عشرين".split()}, **{w: 30 for w in "tlatin تلاتين".split()},
         **{w: 40 for w in "rb3in reb3in ربعين".split()}, **{w: 50 for w in "khamsin khmsin خمسين".split()},
         **{w: 60 for w in "sttin settin ستين".split()}, **{w: 70 for w in "seb3in sb3in سبعين".split()},
         **{w: 80 for w in "tmanin tmenin تمانين".split()}, **{w: 90 for w in "tes3in ts3in تسعين".split()}}
_CONNECT = {"w", "o", "و"}
_CURRENCY = set("dirham dirhams dh dhs mad درهم دراهم".split())


def _core(tok: str) -> str:
    return tok.strip(_PUNCT).lower()


def _word(tok: str, table) -> str | None:
    """Mot présent dans la table, en acceptant le « و » collé (« وخمسين »)."""
    c = _core(tok)
    if c in table:
        return c
    if c.startswith("و") and c[1:] in table:
        return c[1:]
    return None


def normalize_numbers(text: str) -> str:
    if "\n" in text:                          # ligne par ligne : les retours à la ligne comptent pour B
        return "\n".join(normalize_numbers(line) for line in text.split("\n"))
    words = text.split()
    out, i = [], 0
    while i < len(words):
        # --- suite de >= 8 chiffres dictés (téléphone, CIN...) -> chiffres collés
        j = i
        while j < len(words) and _core(words[j]) in _DIGIT:
            j += 1
        if j - i >= 8:
            digits = "".join(str(_DIGIT[_core(w)]) for w in words[i:j])
            out.append(digits + words[j - 1][len(words[j - 1].rstrip(_PUNCT)):])
            i = j
            continue
        # --- montant en lettres suivi d'une devise -> nombre
        total, j, last = 0, i, None
        while j < len(words):
            w = words[j]
            if _core(w) in _CONNECT and total:
                j += 1
                continue
            m = _word(w, _THOUSAND_MULT)
            if m and j + 1 < len(words) and _core(words[j + 1]) in _ALAF:
                total += _THOUSAND_MULT[m] * 1000
                j += 2
                last = j
                continue
            for table in (_KILO, _HUNDREDS, _TENS):
                k = _word(w, table)
                if k:
                    total += table[k]
                    j += 1
                    last = j
                    break
            else:
                break
        if total and last and last < len(words) and _core(words[last]) in _CURRENCY:
            out.append(str(total))
            i = last
            continue
        out.append(words[i])
        i += 1
    return " ".join(out)


# =============================================================================
# 2. incident_type — par PRIORITÉ (un message ne décrit qu'un incident)
# =============================================================================
_TYPE_RULES = [
    ("failed_transfer",
     r"vi?r[e]?ment|viement|virment|transfert|تحويل|فيرمون|فيرمان|lmostafid|المستفيد|b[ée]n[ée]ficiaire"),
    ("card_swallowed_atm",
     r"bl[ae]3|tbl3|tbel3|tbla3|بلع|تبلع|aval[ée]|coinc[ée]|swal+[oa]w|"
     # « tsrtat » = elle a été avalée : tsrtat, tssrtat, tsertat, tesrtat, srtat, tsartat, srtha…
     r"\bt?[ae]?s+[ae]?r+[ae]?t+(?:at|et|t|ha|ouha|o)\b|تسرط|سرط|"
     r"mchat\b.{0,30}?\bf\s*(?:l\s*)?(?:guichi|gichi|gab|mwazi3|guichet)\b|مشات\s+فال|kla(?:ha|t)\s+l?\s*(?:gab|guichi)"),
    ("unrecognized_transaction",
     r"kh?asm|khamou|خصم|خصمو|ma\s*drt(?:ou|o|ha|ihach)|ما\s*درت(?:و|ه)|reconna[iî]|pas\s+effectu|non\s+reconnu|"
     r"pr[ée]l[èe]vement|عملية\s+(?:\S+\s+){0,6}?ما\s*درت|op[ée]ration\s+(?:\S+\s+){0,6}?(?:pas|non)|ma\s*kan3rfouch"),
    ("stolen_card",
     r"t?sr[a]?9|sar9|سرق|تسرق|vol[ée]|\bvol\b|kriss|كريسا|tgriss|grissa|دوها|dawha|daw?houli|chefra|شفار|stolen"),
    ("lost_card",
     r"da3[ae]t|dia3|di3t|ضاع|ضيع|perdu|perte|disparu|t[ae]?l[ae]?f(?:at|et|t)\b|تلف|ta7[e]?t|taht|طاحت|"
     r"ma\s*l9it(?:ha|hach)|ما\s*لقيتهاش|lost|"
     # « mchat liya la carte » = elle est partie (si c'est dans un GAB, la règle GAB passe avant)
     r"mchat\s+(?:(?:li|lia|liya|leya|lya|lih?a)\s+)?(?:la\s+|l\s*)?(?:carte|karta|kart|bita9a|bitaqa)|"
     r"مشات\s+(?:ليا\s+|لي\s+)?(?:الكارط|لاكارط|البطاقة|الكارطة)"),
]
_TYPE_RX = [(t, re.compile(rx, re.IGNORECASE)) for t, rx in _TYPE_RULES]


def find_incident_type(text: str):
    for t, rx in _TYPE_RX:
        if rx.search(text):
            return t
    return None


# =============================================================================
# 3. full_name — mot déclencheur puis 2 à 4 mots
# =============================================================================
_NAME_CUE = re.compile(
    r"(?:smiti|smiyti|smitii|ism\s+dyali|ismi|esmi|ana\s+(?:hwa|smiti)?|je\s+m'?appelle|"
    r"mon\s+nom\s+(?:est|c'est|:)|nom\s*:|name\s*:|سميتي|اسمي|الاسم\s+ديالي|أنا|انا|معاك)\s*[:,]?\s*",
    re.IGNORECASE)
_NAME_STOP = re.compile(
    r"(?:w|o|et|cin|tel|t[ée]l|numero|num[ée]ro|numro|raqm|rqm|carte|carta|la|l|dyali|rani|kan|kont|"
    r"lbare7|lyoum|bghit|3endi|3ndi|f|fi|men|mn|ou|à|de|du|liya|leya|lia|lya|lik|ma|ليا|حيت|و|رقم|"
    r"ديالي|البطاقة|الكارط|بغيت|ما|كنت|نمرتي|tilifon|merci|choukran|cordialement|شكرا)",
    re.IGNORECASE)
_WORD = re.compile(r"[A-Za-zÀ-ÿ؀-ۿ][A-Za-zÀ-ÿ؀-ۿ'\-]*")


def find_name(text: str):
    found = None
    for m in _NAME_CUE.finditer(text):
        if m.start() > 0 and re.match(r"[A-Za-z؀-ۿ]", text[m.start() - 1]) and \
                text[m.start() - 1] not in "و":
            continue                                   # « ana » au milieu d'un mot
        words, pos = [], m.end()
        for w in _WORD.finditer(text, m.end()):
            gap = text[pos:w.start()]
            if re.search(r"[\d.,;!?\n،؟:]", gap) or _NAME_STOP.fullmatch(w.group()) \
                    or any(rx.match(w.group()) for _, rx in _TYPE_RX) \
                    or re.match(r"\d", text[w.end():w.end() + 1]) \
                    or (len(w.group()) <= 2 and re.match(r"\s?\d", text[w.end():w.end() + 2])):
                break                                  # « as284 », « AS 28467 » : début de CIN, pas un nom
            words.append(w.group())
            pos = w.end()
            if len(words) == 4:
                break
        name = clean_name(" ".join(words)) if len(words) >= 2 else None
        if name:
            found = name                               # dernière occurrence valide gagne
    return found


# =============================================================================
# 4. card_last4 — 4 chiffres juste après un mot « carte »
# =============================================================================
_CARD_CUE = re.compile(
    r"(?:carte|carta|card|bita9a|bitaqa|البطاقة(?!\s+الوطنية)|الكارط|لاكارط|ar9am|chiffres|digits|"
    r"finissant|katsali|كتسالي|\*{2,}|آخر|akhir)", re.IGNORECASE)
_FOUR = re.compile(r"(?<!\d)(\d{4})(?!\d|[.,]\d|\s*(?:dh|mad|dirham|درهم))", re.IGNORECASE)


def find_last4(text: str):
    found = None
    for m in _CARD_CUE.finditer(text):
        win = text[m.end():m.end() + 45]           # fenêtre large : ne pas couper 0722127396 en "0722"
        d = _FOUR.search(win)
        if d and d.start() > 30:
            d = None
        # une année de date (18/09/2026, 2026-09-18, "fi 2026") n'est pas un numéro de carte
        is_year = d and re.fullmatch(r"(19|20)\d\d", d.group(1)) and (
            re.search(r"[/\-]\s*$", win[:d.start()]) or re.match(r"\s*[/\-]\d", win[d.end():])
            or re.search(r"(?:fi|f|en|sana|عام|سنة|في)\s*$", win[:d.start()], re.IGNORECASE))
        if d and not is_year:
            found = clean_last4(d.group(1))
    full = re.findall(r"(?<!\d)(\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4})(?!\d)", text)
    if full:
        found = clean_last4(full[-1]) or found
    return found


# =============================================================================
# 5. amount_mad — nombre + devise, ou après « montant / المبلغ » ; jamais un solde
# =============================================================================
_AMOUNT = re.compile(
    r"(\d[\d\s.,]*\d|\d)\s*(?:dh|dhs|mad|dirhams?|درهم|دراهم)(?![A-Za-z])|"
    r"(?:montant|mablagh|lmablagh|المبلغ|somme)\s*(?:de|dyal|ديال|:|est|howa)?\s*(?:\S+\s+){0,3}?(\d[\d\s.,]*\d|\d)",
    re.IGNORECASE)


def find_amount(text: str):
    vals = []
    for m in _AMOUNT.finditer(text):
        v = parse_amount((m.group(1) or m.group(2) or "").strip())
        if v and not is_balance(v, text):
            vals.append(v)
    return vals[-1] if vals else None


# =============================================================================
# 6. city
# =============================================================================
def find_city(text: str):
    toks = [t for t in re.split(r"[\s,.;!?،؟]+", text) if t]
    found = None
    for i, tok in enumerate(toks):
        for cand in (tok, " ".join(toks[i:i + 2])):       # « dar lbida », « الدار البيضاء »
            c = clean_city(cand)
            if c:
                found = c
    return found


# =============================================================================
# 7. hors périmètre
# =============================================================================
_COMPLAINT = re.compile(r"nchki|chikaya|شكاية|نشكي|r[ée]clamation|probl[èe]me|mochkil|مشكل|incident|"
                        # parler de sa carte ou d'un virement = dans le périmètre (on demandera quoi)
                        r"\b(?:la\s+|l)?(?:carte|carta|karta|kart|bita9a|bitaqa|cb|gab|guichi)\b|"
                        r"الكارط|لاكارط|البطاقة(?!\s+الوطنية)|كارط|virement|فيرمون|تحويل",
                        re.IGNORECASE)
_GREETING = re.compile(r"^\W*(salam|slm|bonjour|bonsoir|hello|hi|ahlan|سلام|السلام|مرحبا)\b", re.IGNORECASE)


# =============================================================================
# API
# =============================================================================
# =============================================================================
# 8. DarijaBERT (optionnel) : vecteur du message comparé aux prototypes des 5 types
# =============================================================================
#   INCIDENT_MODE=hybrid (défaut) : regex d'abord, DarijaBERT si la regex ne trouve rien
#   INCIDENT_MODE=bert            : DarijaBERT d'abord, regex si DarijaBERT n'est pas sûr
#   INCIDENT_MODE=regex           : regex seule
#   INCIDENT_CLF_DIR=models/incident_clf (dossier produit par `python3 -m agent.incident_clf train`)
_CLF = {"model": None, "tried": False}


def get_classifier():
    """Charge le modèle UNE fois ; None s'il n'est pas entraîné ou si torch manque."""
    if not _CLF["tried"]:
        _CLF["tried"] = True
        if os.environ.get("INCIDENT_MODE", "hybrid") != "regex":
            from pathlib import Path
            d = Path(os.environ.get("INCIDENT_CLF_DIR")
                     or Path(__file__).resolve().parent.parent / "models" / "incident_clf")
            if (d / "prototypes.pt").exists():
                try:
                    from agent.incident_clf import IncidentClassifier
                    _CLF["model"] = IncidentClassifier(d, threshold=float(os.environ.get("INCIDENT_THRESHOLD", 0.6)))
                except Exception as e:                      # la démo ne doit jamais planter
                    print(f"[incident_clf] désactivé : {type(e).__name__}: {e}")
    return _CLF["model"]


def classify_incident(turns, text):
    regex = find_incident_type(text)
    clf = get_classifier()
    if clf is None:
        return regex
    mode = os.environ.get("INCIDENT_MODE", "hybrid")
    if mode == "hybrid" and (regex or not _COMPLAINT.search(text)):
        return regex        # regex sûre, ou message hors domaine (pas de carte/virement) : pas de BERT
    try:
        bert = clf.predict(turns)["incident_type"]
    except Exception:
        bert = None
    return bert or regex


def extract(user_turns, today: str) -> dict:
    turns = [user_turns] if isinstance(user_turns, str) else list(user_turns or [])
    raw = "\n".join(turns)
    text = normalize_numbers(raw)
    f = {k: None for k in FIELDS}
    f["incident_type"] = classify_incident(turns, text)
    f["full_name"] = find_name(text)
    f["cin"] = parse_single("cin", text, today)
    f["phone"] = parse_single("phone", text, today)
    f["card_last4"] = find_last4(text)
    f["amount_mad"] = find_amount(text)
    f["incident_date"] = find_date(text, today)
    f["city"] = find_city(text)

    core = [f[k] for k in ("incident_type", "full_name", "cin", "phone", "card_last4", "amount_mad")]
    if not any(core) and not _COMPLAINT.search(text) and not (
            _GREETING.search(text) and len(text.split()) <= 3):
        return {"status": "out_of_scope", "fields": {k: None for k in FIELDS}, "missing": []}

    missing = [k for k in required_fields(f["incident_type"]) if f[k] is None]
    return {"status": "complete" if not missing else "needs_clarification",
            "fields": f, "missing": missing}
