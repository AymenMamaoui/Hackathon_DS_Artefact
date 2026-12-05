"""Dates d'incident calculees en code a partir de `today`.

Retourne la date (YYYY-MM-DD) de la DERNIERE expression de date trouvee (auto-corrections),
ou None. Jamais de date dans le futur.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

from agent.engine.normalize import numbers_to_digits

# 0 = lundi ... 6 = dimanche
WEEKDAYS = {
    "lundi": 0, "mardi": 1, "mercredi": 2, "jeudi": 3, "vendredi": 4, "samedi": 5, "dimanche": 6,
    "tnin": 0, "letnin": 0, "ltnin": 0, "etnin": 0, "lethnin": 0,
    "tlat": 1, "tlata": 1, "ttlat": 1, "ttlata": 1, "tlate": 1,
    "larb3": 2, "arb3": 2, "larba3": 2, "arba3": 2, "rb3": 2, "larbe3": 2, "larb3a": 2, "larbe3a": 2, "larba3a": 2,
    "lkhmis": 3, "khmis": 3, "lekhmis": 3, "l5mis": 3, "5mis": 3,
    "jem3a": 4, "jm3a": 4, "ljem3a": 4, "ljm3a": 4, "jouma3a": 4, "jem3": 4,
    "sebt": 5, "sbt": 5, "ssebt": 5, "ssbt": 5,
    "l7ed": 6, "7ed": 6, "lhed": 6, "lahad": 6, "l7add": 6, "had": 6,
    "الاثنين": 0, "الإثنين": 0, "التنين": 0, "تنين": 0, "الثلاثاء": 1, "الثلاث": 1, "التلات": 1, "تلات": 1,
    "الأربعاء": 2, "الاربعاء": 2, "الاربع": 2, "لاربع": 2, "الخميس": 3, "خميس": 3,
    "الجمعة": 4, "جمعة": 4, "الجمعه": 4, "السبت": 5, "سبت": 5, "الأحد": 6, "الاحد": 6, "الحد": 6, "حد": 6,
}
# mots ambigus en darija ("had" = ce/cette, "tlata" = 3) : seulement apres "nhar"/"نهار"/"le"
AMBIGUOUS = {"had", "tlata", "tlate", "tlat", "ttlat", "ttlata", "7ed", "rb3", "حد", "تلات", "خميس", "جمعة", "سبت", "تنين", "tnin", "sebt",
             "sbt", "khmis", "jem3a", "jm3a"}
DAY_PREFIX = r"(?:nhar|nhare|n'har|enhar|lnhar|le|ce|نهار|النهار|يوم|lyoum dyal)\s+"

MONTHS = {
    "janvier": 1, "janv": 1, "fevrier": 2, "février": 2, "fev": 2, "mars": 3, "avril": 4, "abril": 4,
    "mai": 5, "may": 5, "maio": 5, "juin": 6, "younyou": 6, "yunyu": 6, "juillet": 7, "yulyuz": 7, "youlyouz": 7,
    "aout": 8, "août": 8, "ghocht": 8, "ghosht": 8, "septembre": 9, "shtanbir": 9, "octobre": 10, "oktobar": 10,
    "novembre": 11, "nonbir": 11, "décembre": 12, "decembre": 12, "dujanbir": 12,
    "يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "ابريل": 4, "ماي": 5, "يونيو": 6, "يوليوز": 7, "يوليو": 7,
    "غشت": 8, "أغسطس": 8, "شتنبر": 9, "سبتمبر": 9, "أكتوبر": 10, "اكتوبر": 10, "نونبر": 11, "نوفمبر": 11,
    "دجنبر": 12, "ديسمبر": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}

RELATIVE = [
    # (regex, decalage en jours) ; l'ordre compte (plus specifique d'abord)
    (r"\b(?:awel|awwel|wel|qbel|9bel)\s*(?:l?bare7|l?bareh|l?bar7|lbar[h7])\b", -2),
    (r"avant[\s-]hier", -2),
    (r"(?:أول|اول|قبل)\s*(?:البارح|امس|أمس)", -2),
    (r"\b(?:l?bare7|l?bareh|lbar7|lbarh|lbari7|lbare|hier)\b", -1),
    (r"(?:البارح|البارحة|امس|أمس|البارحه)", -1),
    (r"\b(?:lyoum|lyom|l'youm|lyoma|aujourd'?hui|ce matin|had sba7|had sbah|had lsba7|had l3chiya|"
     r"daba chwiya|ghir daba|tout à l'heure|tout a l'heure)\b", 0),
    (r"(?:اليوم|ليوم|هاد الصباح|هاد الصباح|دابا|هاد العشية)", 0),
]
AGO = [
    r"\b(?:9bel|qbel|9bl|qbl)\s+(\d+)\s*(?:iyam|ayam|youm|yam|jours?|nhar)\b",
    r"\bil y a\s+(\d+)\s*jours?\b",
    r"\b(\d+)\s*(?:jours?|iyam|ayam)\s*(?:avant|de ça|de cela|hadi|hadu|fatu|fato)\b",
    r"(?:قبل|من)\s*(\d+)\s*(?:ايام|أيام|يام|ايامات|يوم)",
]
WEEKS_AGO = [r"\b(?:9bel|qbel)\s+(?:(\d+)\s*)?(?:simana|semaine|osbou3|jem3a)\b", r"\bil y a\s+(?:(\d+)\s*)?semaines?\b",
             r"(?:قبل)\s*(?:(\d+)\s*)?(?:سيمانة|أسبوع|اسبوع|جمعة)"]


def _most_recent_weekday(today: date, wd: int) -> date:
    delta = (today.weekday() - wd) % 7
    return today - timedelta(days=delta or 7)  # strictement avant today


def _absolute(d: int, m: int, y: int | None, today: date) -> date | None:
    try:
        if y is None:
            cand = date(today.year, m, d)
            if cand > today:
                cand = date(today.year - 1, m, d)
            return cand
        if y < 100:
            y += 2000
        cand = date(y, m, d)
        return cand if cand <= today else None
    except ValueError:
        return None


def parse_today(value) -> date | None:
    if isinstance(value, date):
        return value
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", str(value or ""))
    return date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def find_dates(text: str, today: date) -> list[tuple[int, date]]:
    """Liste (position, date) de toutes les expressions de date reconnues."""
    t = numbers_to_digits(text).lower()
    found: list[tuple[int, date]] = []
    taken: list[tuple[int, int]] = []

    def add(m, d):
        if d is None or d > today:
            return
        s, e = m.span()
        if any(s < te and e > ts for ts, te in taken):
            return
        taken.append((s, e))
        found.append((s, d))

    # ISO / numerique
    for m in re.finditer(r"\b(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})\b", t):
        add(m, _absolute(int(m.group(3)), int(m.group(2)), int(m.group(1)), today))
    # dates numeriques : "/" ou "-" (le "." est reserve aux telephones 06.07.23...), jamais collees a d'autres chiffres
    for m in re.finditer(r"(?<![\d./-])(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?(?![\d/-]|\.\d)", t):
        if int(m.group(2)) <= 12:
            add(m, _absolute(int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) else None, today))
    for m in re.finditer(r"(?<![\d./-])(\d{1,2})\.(\d{1,2})\.(20\d{2})(?![\d/-]|\.\d)", t):
        if int(m.group(2)) <= 12:
            add(m, _absolute(int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) else None, today))
    # "12 mars (2026)"
    month_alt = "|".join(sorted(map(re.escape, MONTHS), key=len, reverse=True))
    for m in re.finditer(rf"\b(\d{{1,2}})\s*(?:er|من|dyal|de)?\s*({month_alt})(?:\s+(20\d{{2}}))?", t):
        add(m, _absolute(int(m.group(1)), MONTHS[m.group(2)], int(m.group(3)) if m.group(3) else None, today))
    # relatif
    for pat, off in RELATIVE:
        for m in re.finditer(pat, t):
            add(m, today + timedelta(days=off))
    for pat in AGO:
        for m in re.finditer(pat, t):
            n = int(m.group(1))
            if 0 <= n <= 60:
                add(m, today - timedelta(days=n))
    for pat in WEEKS_AGO:
        for m in re.finditer(pat, t):
            n = int(m.group(1)) if m.group(1) else 1
            if 0 < n <= 8:
                add(m, today - timedelta(days=7 * n))
    # jours de la semaine
    for word, wd in sorted(WEEKDAYS.items(), key=lambda x: -len(x[0])):
        w = re.escape(word)
        pat = rf"{DAY_PREFIX}(?:l|el|al)?{w}\b" if word in AMBIGUOUS else rf"(?<![\w؀-ۿ]){w}(?![\w؀-ۿ])"
        for m in re.finditer(pat, t):
            add(m, _most_recent_weekday(today, wd))
    return sorted(found)


def extract_date(text: str, today) -> str | None:
    today = parse_today(today)
    if today is None:
        return None
    found = find_dates(text, today)
    return found[-1][1].isoformat() if found else None
