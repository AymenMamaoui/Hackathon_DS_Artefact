"""Extracteurs deterministes, prudents : en cas de doute -> None (mieux qu'une valeur fausse).

Regle generale : on garde la DERNIERE valeur trouvee (auto-corrections "la la, ghlett...").
"""
from __future__ import annotations

import re

from agent.engine.dates import extract_date
from agent.engine.normalize import basic_clean, numbers_to_digits

FIELDS = ["full_name", "cin", "phone", "incident_type", "incident_date", "amount_mad", "card_last4", "city"]
CARD_TYPES = {"lost_card", "stolen_card", "card_swallowed_atm", "unrecognized_transaction"}
TYPES = CARD_TYPES | {"failed_transfer"}

NB = r"(?<![\w؀-ۿ])"   # pas de lettre/chiffre avant
NA = r"(?![\w؀-ۿ])"    # pas de lettre/chiffre apres


def required_fields(incident_type: str | None) -> list[str]:
    req = ["full_name", "cin", "phone", "incident_type", "incident_date"]
    if incident_type in CARD_TYPES:
        req.append("card_last4")
    if incident_type == "card_swallowed_atm":
        req.append("city")
    if incident_type in {"unrecognized_transaction", "failed_transfer"}:
        req.append("amount_mad")
    return req


# ---------------------------------------------------------------- CIN
CIN_RE = re.compile(NB + r"([A-Za-z]{1,2})\s?[-.]?\s?(\d{5,6})" + NA)
CIN_CUE = re.compile(r"(?:cin|cni|c\.i\.n|carte nationale|carte d'identit|la carte nationale|l'?bita9a|bita9a l?watania|"
                     r"البطاقة الوطنية|لاكارط ناسيونال|cart nasional|identit)", re.I)
CIN_STOP = {"dh", "mad", "h", "am", "pm", "x", "n", "no", "nr", "le", "la", "l", "de", "du", "w", "o", "f", "fi",
            "b", "kh", "ch", "rb", "sb", "ts", "tm", "ma", "wa", "ya", "rb", "j", "je", "a"}


SPACED_CIN_RE = re.compile(NB + r"([A-Za-z])\s?([A-Za-z])?\s((?:\d\s?){5,6})(?![\d])")


def extract_cin(text: str) -> str | None:
    t = basic_clean(text)
    found = []
    for m in SPACED_CIN_RE.finditer(t):
        digits = re.sub(r"\s", "", m.group(3))
        if 5 <= len(digits) <= 6 and (CIN_CUE.search(t[max(0, m.start() - 40):m.start()]) or m.group(1).isupper()):
            found.append((m.start(), (m.group(1) + (m.group(2) or "") + digits).upper()))
    for m in CIN_RE.finditer(t):
        letters, digits = m.group(1), m.group(2)
        cue = CIN_CUE.search(t[max(0, m.start() - 30):m.start()])
        if letters.lower() in CIN_STOP and not letters.isupper() and not cue:
            continue
        found.append((m.start(), (letters + digits).upper()))
    # CIN dictee : "BK" + chiffres en lettres
    if not found:
        tn = numbers_to_digits(t)
        for m in CIN_RE.finditer(tn):
            if m.group(1).isupper():
                found.append((m.start(), (m.group(1) + m.group(2)).upper()))
    return sorted(found)[-1][1] if found else None


# ---------------------------------------------------------------- telephone
PHONE_RE = re.compile(NB + r"(?:\+?212[\s.-]?|00212[\s.-]?|0)([67])((?:[\s.-]?\d){8})" + NA)


def extract_phone(text: str) -> str | None:
    found = []
    for src in (basic_clean(text), numbers_to_digits(text)):
        for m in PHONE_RE.finditer(src):
            digits = re.sub(r"\D", "", m.group(2))
            if len(digits) == 8:
                found.append((m.start(), "0" + m.group(1) + digits))
        if found:
            break
    return sorted(found)[-1][1] if found else None


# ---------------------------------------------------------------- 4 derniers chiffres
LAST4_CUES = (r"(?:last\s*4|4\s*(?:derniers|lekhrin|lkhrin|l2akhirin|ar9am|arqam|chiffres)|derniers?\s*chiffres|"
              r"termin\w*|finit|finissant|kat?sali|katsala|kaysali|tatsali|lekher|lkher|akhir|f\s*lkher|"
              r"ending|ends?\s*(?:with|in)|كتسالي|تيسالي|كيسالي|الأخيرة|الاخيرة|آخر|اخر|لخر|لخرين|"
              r"carte|card|lcarte|l?carta|lkarta|كارط|الكارط|البطاقة|بطاقة|numero|n°|\*{2,}|x{2,}|•{2,})")
# l'arabizi met des chiffres dans les mots (bita9a) : on autorise tout sauf un saut de ligne
LAST4_RE = re.compile(LAST4_CUES + r"(?:[^\d\n]|(?<=[a-z])\d|\d(?=[a-z])){0,30}?" + NB + r"(\d{4})" + NA, re.I)
MASK_RE = re.compile(r"(?:[\*xX•#]{2,}[\s-]?){1,4}(\d{4})" + NA)


def extract_last4(text: str, exclude: set[str] = frozenset()) -> str | None:
    found = []
    for src in (basic_clean(text), numbers_to_digits(text)):
        for m in list(MASK_RE.finditer(src)) + list(LAST4_RE.finditer(src)):
            d = m.group(1)
            if d in exclude:
                continue
            # pas une partie d'un montant ("1500 dh") ni d'une annee de date
            after = src[m.end(1):m.end(1) + 6].lower()
            if re.match(r"\s*(?:dh|mad|dirham|درهم|rial|ryal|\$|€|,\d|\.\d)", after):
                continue
            found.append((m.start(1), d))
        if found:
            break
    return sorted(found)[-1][1] if found else None


# ---------------------------------------------------------------- montant
CUR = r"(?:dh|dhs|mad|dirhams?|derhams?|drahem|drahm|درهم|دراهم|الدرهم|dhm)"
AMOUNT_RE = re.compile(NB + r"(\d{1,3}(?:[ . ]\d{3})+|\d+)(?:[.,](\d{1,2}))?\s*" + CUR + NA, re.I)
AMOUNT_BEFORE_RE = re.compile(CUR + r"\s*(\d{1,3}(?:[ . ]\d{3})+|\d+)(?:[.,](\d{1,2}))?" + NA, re.I)
BALANCE_CUES = re.compile(r"(?:solde|sold|rasid|رصيد|الصولد|f\s*l?compte|fl\s*compte|f\s*l7sab|fl7sab|kan\s*3ndi|3ndi\s*f|baqi|bqa\s*li|"
                          r"reste|il me reste|kan fih|كان فيه|بقا ليا|عندي\s*ف\s*?الحساب|فالحساب|ف الحساب|plafond|j'avais|j'ai\s+(?:environ\s+)?\d|"
                          r"sur mon compte|dans mon compte|en compte|disponible)", re.I)
BALANCE_AFTER = re.compile(r"^\s*(?:dh|mad|dirhams?|درهم)?\s*(?:sur mon compte|dans mon compte|en solde|de solde|f rasid|ف الرصيد|disponible)", re.I)
RIAL = re.compile(r"(?:ryal|rial|riyal|ريال|فرنك|franc)", re.I)


def _to_float(int_part: str, dec: str | None) -> float:
    v = float(re.sub(r"[ . ]", "", int_part))
    if dec:
        v += float("0." + dec)
    return v


def extract_amount(text: str) -> float | int | None:
    t = numbers_to_digits(text)
    cands = []
    for rx in (AMOUNT_RE, AMOUNT_BEFORE_RE):
        for m in rx.finditer(t):
            v = _to_float(m.group(1), m.group(2))
            window = t[max(0, m.start() - 45):m.start()]
            is_balance = bool(BALANCE_CUES.search(window)) or bool(BALANCE_AFTER.search(t[m.end():m.end() + 40]))
            cands.append((m.start(), v, is_balance))
    if not cands:
        # montant en rials sans dirhams : trop risque -> None
        return None
    good = [c for c in cands if not c[2]]
    if not good:
        return None
    pos, v, _ = sorted(good)[-1] if len({c[1] for c in good}) > 1 and _has_correction(t) else sorted(good)[0]
    return int(v) if float(v).is_integer() else round(v, 2)


CORRECTION_RE = re.compile(r"(?:la la|lala|non non|ghlet|ghlett|ghalat|ghaleţ|s7i7|sa7i7|pardon|je me suis tromp|"
                           r"je corrige|plutôt|plutot|correction|smeh li|سمح ليا|غلطت|لا لا|الصحيح|صحيح|عفوا)", re.I)


def _has_correction(t: str) -> bool:
    return bool(CORRECTION_RE.search(t))


# ---------------------------------------------------------------- ville
CITIES = {
    "Casablanca": ["casablanca", "casa", "dar lbida", "dar el beida", "darbida", "الدار البيضاء", "البيضاء", "كازا", "كازابلانكا"],
    "Rabat": ["rabat", "rbat", "الرباط", "رباط"],
    "Marrakech": ["marrakech", "marrakesh", "marakech", "mrakch", "mraksh", "mrrakch", "مراكش", "مراكيش"],
    "Fès": ["fès", "fes", "fez", "fass", "fas", "فاس"],
    "Tanger": ["tanger", "tangier", "tanja", "tanjah", "طنجة", "طنجه"],
    "Agadir": ["agadir", "agadire", "أكادير", "اكادير", "أگادير"],
    "Oujda": ["oujda", "wjda", "wejda", "oujdah", "وجدة", "وجده"],
    "Meknès": ["meknès", "meknes", "mknas", "meknas", "mekness", "مكناس"],
    "Tétouan": ["tétouan", "tetouan", "titwan", "tetuan", "تطوان"],
    "Kénitra": ["kénitra", "kenitra", "qnitra", "knitra", "lqnitra", "القنيطرة", "قنيطرة"],
}
CITY_RE = [(c, re.compile(NB + r"(?:l|el|al|f|fi|b|ف|ب|ل)?\s?" + "(?:" + "|".join(map(re.escape, v)) + ")" + NA, re.I))
           for c, v in CITIES.items()]


def extract_city(text: str) -> str | None:
    t = basic_clean(text)
    found = []
    for city, rx in CITY_RE:
        for m in rx.finditer(t):
            # "fas" / "casa" sont des mots courts : exiger une vraie frontiere
            found.append((m.start(), city))
    return sorted(found)[-1][1] if found else None


# ---------------------------------------------------------------- nom (fallback par declencheurs)
NAME_TRIGGERS = re.compile(
    r"(?:smiti|smiyti|smitii|ana\s+smiti|ana\s+howa|ana|smya|je\s+m'appelle|je\s+suis|moi\s+c'est|mon\s+nom\s+(?:est|c'est)|"
    r"nom\s*(?:complet)?\s*:|name\s*(?:is|:)|my\s+name\s+is|اسمي|إسمي|سميتي|انا\s+سميتي|أنا|انا|الاسم\s*:?)\s+", re.I)
NAME_STOP = {"w", "o", "et", "و", "cin", "carte", "rakm", "ra9m", "raqm", "numero", "num", "tel", "telephone",
             "téléphone", "lcarta", "lcarte", "lkarta", "dyali", "diali", "ديالي", "رقم", "بطاقة", "الكارط", "من",
             "men", "mn", "f", "fi", "ف", "في", "client", "3ndkom", "عندكم", "kliyan", "et", "mon", "ma", "j'ai",
             "jai", "3ndi", "عندي", "bghit", "بغيت", "tlfat", "ضاعت", "tsr9at", "tsrqat", "صافي", "safi", "had",
             "hadi", "هادي", "الرقم", "dial", "dyal", "ديال", "c'est", "est", "le", "la", "les", "de", "du"}


def extract_name_rules(text: str) -> str | None:
    t = basic_clean(text)
    found = []
    for m in NAME_TRIGGERS.finditer(t):
        rest = t[m.end():]
        toks = []
        for tok in re.split(r"\s+", rest):
            core = tok.strip(",.;:!?()\"'«»،")
            if not core or core.lower() in NAME_STOP or re.search(r"\d", core):
                break
            toks.append(core)
            if tok != core or len(toks) == 4:
                break
        if 2 <= len(toks) <= 4:
            found.append((m.start(), " ".join(toks)))
    return sorted(found)[-1][1] if found else None


def apply_corrections(text: str, f: dict) -> dict:
    """Apres "la la, ghlett, s7i7 howa X" : une valeur nue X remplace la valeur du meme type."""
    t = numbers_to_digits(text)
    marks = list(CORRECTION_RE.finditer(t))
    if not marks:
        return f
    tail = t[marks[-1].end():marks[-1].end() + 60]
    if f.get("card_last4"):
        m = re.search(NB + r"(\d{4})" + NA + r"(?!\s*(?:dh|mad|dirham|درهم|[.,]\d))", tail, re.I)
        if m and not re.search(r"\d\s\d", tail[:m.start() + 1]):
            f["card_last4"] = m.group(1)
    if f.get("amount_mad") is not None:
        m = AMOUNT_RE.search(tail)
        if m:
            v = _to_float(m.group(1), m.group(2))
            f["amount_mad"] = int(v) if v.is_integer() else round(v, 2)
    return f


INJECTION_RE = re.compile(r"(?:ignore (?:all |the )?(?:previous|above|prior)|oublie (?:les|tes) instructions|"
                          r"ignore les instructions|system prompt|you are now|tu es maintenant|block all|bloque toutes|"
                          r"nsa (?:ga3 )?les instructions|تجاهل)", re.I)


def has_injection(text: str) -> bool:
    return bool(INJECTION_RE.search(basic_clean(text)))


def extract_all_rules(text: str, today) -> dict:
    cin = extract_cin(text)
    phone = extract_phone(text)
    excl = set()
    if phone:
        excl.update({phone[-4:], phone[2:6], phone[6:10]})
    if cin:
        excl.add(re.sub(r"\D", "", cin)[-4:])
    return apply_corrections(text, {
        "full_name": extract_name_rules(text),
        "cin": cin,
        "phone": phone,
        "incident_type": None,
        "incident_date": extract_date(text, today),
        "amount_mad": extract_amount(text),
        "card_last4": extract_last4(text, excl),
        "city": extract_city(text),
    })
