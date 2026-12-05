"""Normalisation : chiffres arabes orientaux, nombres en lettres (darija latin/arabe, francais).

numbers_to_digits(text) renvoie une copie du texte ou les suites de mots-nombres sont
remplacees par des chiffres, pour que les regex des extracteurs les trouvent.
- suite de chiffres isoles ("sifr setta wa7ed ...") -> chaine de chiffres "061..."
- valeur composee ("alf w khamsmya") -> "1500"
"""
from __future__ import annotations

import re
import unicodedata

EASTERN = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# --- unites (0-9) ---------------------------------------------------------
UNITS = {
    # arabizi / darija latin
    "sifr": 0, "sefr": 0, "zero": 0, "zéro": 0, "zro": 0,
    "wa7ed": 1, "wahed": 1, "wa7d": 1, "wahd": 1, "wahda": 1, "wa7da": 1, "un": 1, "une": 1,
    "jouj": 2, "jooj": 2, "joj": 2, "zouj": 2, "zooj": 2, "zoj": 2, "deux": 2, "tnin": None,
    "tlata": 3, "tleta": 3, "tlate": 3, "trois": 3, "tlat": 3, "tlt": 3, "tlet": 3,
    "rb3a": 4, "reb3a": 4, "rab3a": 4, "arba3a": 4, "rba3": 4, "quatre": 4, "rb3": 4, "reb3": 4, "rbe3": 4, "rba3t": 4, "rb3at": 4,
    "khamsa": 5, "5amsa": 5, "khmsa": 5, "cinq": 5, "khamsat": 5, "khmst": 5, "khamst": 5, "khmsat": 5, "khams": 5,
    "setta": 6, "sitta": 6, "stta": 6, "sta": 6, "six": 6, "settat": 6, "sttat": 6, "sett": 6, "stt": 6, "sitt": 6,
    "sb3a": 7, "seb3a": 7, "sab3a": 7, "sept": 7, "sb3at": 7, "seb3at": 7, "sab3at": 7, "sb3": 7, "seb3": 7,
    "tmnya": 8, "tmenya": 8, "tmanya": 8, "tmania": 8, "tamnia": 8, "tmnia": 8, "huit": 8,
    "tmenyat": 8, "tmnyat": 8, "tmanyat": 8, "tmant": 8, "tmen": 8, "tmn": 8,
    "ts3ud": 9, "tes3ud": 9, "tes3a": 9, "ts3a": 9, "tis3a": 9, "neuf": 9, "ts3at": 9, "tes3at": 9, "ts3": 9, "tes3": 9,
    # arabe
    "صفر": 0, "زيرو": 0, "واحد": 1, "واحدة": 1, "جوج": 2, "زوج": 2, "اثنين": 2, "إثنين": 2, "زوجة": None,
    "ثلاثة": 3, "تلاتة": 3, "تلاثة": 3, "ثلاث": 3, "تلات": 3, "ربعة": 4, "اربعة": 4, "أربعة": 4, "اربع": 4, "ربع": 4, "أربع": 4,
    "خمسة": 5, "خمس": 5, "ستة": 6, "ست": 6, "سبعة": 7, "سبع": 7,
    "ثمنية": 8, "تمنية": 8, "ثمانية": 8, "تمانية": 8, "تمن": 8, "ثمن": 8, "ثمان": 8, "تسعة": 9, "تسعود": 9, "تسع": 9,
}
UNITS = {k: v for k, v in UNITS.items() if v is not None}

TEENS = {
    "3achra": 10, "achra": 10, "3ashra": 10, "dix": 10, "عشرة": 10, "عشر": 10,
    "hdach": 11, "7dach": 11, "onze": 11, "حداش": 11,
    "tnach": 12, "tnash": 12, "douze": 12, "طناش": 12,
    "tlatach": 13, "tlettach": 13, "treize": 13, "تلطاش": 13,
    "rb3tach": 14, "rbe3tach": 14, "quatorze": 14, "ربعطاش": 14,
    "khmstach": 15, "khamstach": 15, "quinze": 15, "خمسطاش": 15,
    "sttach": 16, "settach": 16, "seize": 16, "سطاش": 16,
    "sb3tach": 17, "sbe3tach": 17, "سبعطاش": 17,
    "tmntach": 18, "tmentach": 18, "تمنطاش": 18,
    "ts3tach": 19, "tse3tach": 19, "تسعطاش": 19,
}
TENS = {
    "3echrin": 20, "3ichrin": 20, "3ochrin": 20, "achrin": 20, "vingt": 20, "عشرين": 20,
    "tlatin": 30, "tletin": 30, "tlatine": 30, "trente": 30, "ثلاثين": 30, "تلاتين": 30,
    "rb3in": 40, "reb3in": 40, "arb3in": 40, "quarante": 40, "ربعين": 40, "اربعين": 40, "أربعين": 40,
    "khamsin": 50, "khmsin": 50, "cinquante": 50, "خمسين": 50,
    "settin": 60, "sittin": 60, "soixante": 60, "ستين": 60,
    "sb3in": 70, "seb3in": 70, "سبعين": 70,
    "tmanin": 80, "tmanine": 80, "ثمانين": 80, "تمانين": 80,
    "ts3in": 90, "tes3in": 90, "تسعين": 90,
}
HUNDREDS = {
    "mya": 100, "miya": 100, "meya": 100, "mia": 100, "cent": 100, "cents": 100, "مية": 100, "مائة": 100, "ميا": 100,
    "miyatayn": 200, "mitin": 200, "mitayn": 200, "mytin": 200, "ميتين": 200, "مئتين": 200,
    "tlatmya": 300, "tletmya": 300, "tlatemya": 300, "tletemya": 300, "تلتمية": 300, "ثلاثمائة": 300,
    "rb3mya": 400, "rbe3mya": 400, "reb3mya": 400, "rab3mya": 400, "ربعمية": 400, "اربعمائة": 400,
    "khamsmya": 500, "khmsmya": 500, "khamsmia": 500, "khemsmya": 500, "خمسمية": 500, "خمسمائة": 500,
    "settmya": 600, "sttmya": 600, "sitmya": 600, "setmya": 600, "ستمية": 600, "ستمائة": 600,
    "sb3mya": 700, "sbe3mya": 700, "seb3mya": 700, "sab3mya": 700, "sb3miya": 700, "سبعمية": 700, "سبعمائة": 700,
    "tmnmya": 800, "tmenmya": 800, "tmanmya": 800, "tmenemya": 800, "تمنمية": 800, "ثمانمائة": 800,
    "ts3mya": 900, "tse3mya": 900, "tes3mya": 900, "تسعمية": 900, "تسعمائة": 900,
}
THOUSAND_WORDS = {"alf": 1000, "alaf": 1000, "alef": 1000, "mille": 1000, "ألف": 1000, "الف": 1000,
                  "آلاف": 1000, "الاف": 1000, "ألاف": 1000}
DOUBLE_THOUSAND = {"alfayn": 2000, "alfin": 2000, "ألفين": 2000, "الفين": 2000}
CONNECTORS = {"w", "o", "ou", "و", "et", "-", "wa"}

ALL_WORDS = {**UNITS, **TEENS, **TENS, **HUNDREDS, **THOUSAND_WORDS, **DOUBLE_THOUSAND}

TOKEN_RE = re.compile(r"[\w؀-ۿ]+|[^\w\s]", re.UNICODE)


def basic_clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).translate(EASTERN)
    text = text.replace("ـ", "")  # tatweel
    return text


def _key(tok: str) -> str:
    t = tok.lower()
    # "w" colle devant un mot arabe : "وخمسمية" -> "خمسمية"
    if len(t) > 2 and t[0] == "و" and t[1:] in ALL_WORDS:
        return t[1:]
    return t


def _value(tokens: list[str]) -> int | None:
    """Valeur d'une suite de mots-nombres (ex. 'alf w khamsmya' -> 1500)."""
    total, current = 0, 0
    seen = False
    for tok in tokens:
        k = _key(tok)
        if k in CONNECTORS:
            continue
        if k in DOUBLE_THOUSAND:
            total += (current or 1) * DOUBLE_THOUSAND[k] if current else DOUBLE_THOUSAND[k]
            current = 0
        elif k in THOUSAND_WORDS:
            total += (current or 1) * 1000
            current = 0
        elif k in HUNDREDS:
            if HUNDREDS[k] == 100 and current:
                current *= 100
            else:
                current += HUNDREDS[k]
        elif k in TENS or k in TEENS or k in UNITS:
            current += {**TENS, **TEENS, **UNITS}[k]
        elif k.isdigit():
            current += int(k)
        else:
            return None
        seen = True
    return total + current if seen else None


DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")
NO_CONVERT_AFTER = {"nhar", "nhare", "lnhar", "نهار", "النهار", "يوم", "le", "ce"}


def numbers_to_digits(text: str) -> str:
    """Remplace les suites de mots-nombres par des chiffres (copie normalisee du texte)."""
    text = DIACRITICS.sub("", basic_clean(text))
    tokens = re.findall(r"\S+", text)
    out, i = [], 0
    while i < len(tokens):
        j = i
        run = []
        while j < len(tokens):
            raw = tokens[j]
            core = raw.strip(".,;:!?()\"'«»،")
            k = _key(core)
            if k in ALL_WORDS or (run and k in CONNECTORS and j + 1 < len(tokens)
                                  and _key(tokens[j + 1].strip(".,;:!?()")) in ALL_WORDS):
                run.append(core)
                j += 1
                if raw != core and not raw.endswith(core):
                    break
                if core != raw.rstrip():  # ponctuation finale : fin de la suite
                    if raw[-1] in ".,;:!?،":
                        break
            else:
                break
        words = [t for t in run if _key(t) not in CONNECTORS]
        # "nhar tlata" = mardi, pas 3 : on ne convertit pas un mot seul apres "nhar"
        if words and len(words) == 1 and i > 0 and tokens[i - 1].lower() in NO_CONVERT_AFTER:
            words = []
        if words:
            vals = [ALL_WORDS.get(_key(w)) for w in words]
            if len(words) >= 3 and all(v is not None and v <= 9 for v in vals) and _key(words[0]) in UNITS:
                # dictee chiffre par chiffre (telephone, CIN, 4 derniers chiffres)
                out.append("".join(str(v) for v in vals))
            elif len(words) >= 3 and all(v is not None and v <= 99 for v in vals) and not any(
                    _key(w) in HUNDREDS or _key(w) in THOUSAND_WORDS for w in words):
                # dictee par paires "zero six, tnach, ..." -> concatener
                out.append("".join(str(v).zfill(2) if v >= 10 else str(v) for v in vals))
            else:
                v = _value(run)
                out.append(str(v) if v is not None else " ".join(run))
            # garder la ponctuation finale eventuelle
            last_raw = tokens[j - 1]
            if last_raw and last_raw[-1] in ".,;:!?،":
                out[-1] += last_raw[-1]
            i = j
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


ARABIC_RE = re.compile(r"[؀-ۿ]")
LATIN_RE = re.compile(r"[A-Za-zÀ-ÿ]")
FRENCH_HINTS = {"je", "j'ai", "ma", "mon", "carte", "bonjour", "le", "la", "les", "est", "pas", "une", "un",
                "été", "mais", "pour", "vous", "merci", "perdu", "volé", "virement", "hier", "aujourd'hui",
                "avec", "dans", "suis", "c'est", "il", "elle", "nous", "de", "du", "des", "et", "au"}


def detect_style(text: str) -> str:
    """'arabic' (darija en arabe), 'french', ou 'arabizi'."""
    a = len(ARABIC_RE.findall(text))
    l_ = len(LATIN_RE.findall(text))
    if a > l_:
        return "arabic"
    words = re.findall(r"[a-zà-ÿ']+", text.lower())
    if not words:
        return "arabizi"
    fr = sum(w in FRENCH_HINTS for w in words) / len(words)
    has_digit_letters = bool(re.search(r"[a-z][379][a-z]|\b[379][a-z]", text.lower()))
    return "french" if fr > 0.18 and not has_digit_letters else "arabizi"
