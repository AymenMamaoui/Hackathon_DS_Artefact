"""Résolution des dates d'incident, en code, à partir de `today`.

Couvre la darija (arabe et arabizi) et le français :
  - aujourd'hui : lyoum, had sbah, اليوم, هاد الصباح, aujourd'hui, ce matin
  - hier / avant-hier : lbare7, البارح, hier, avant-hier
  - relatif : 9bel 3 iyam, قبل 3 أيام, il y a 3 jours (chiffres ou mots)
  - jour de semaine : nhar tnin, نهار التنين, lundi -> le plus récent AVANT today
  - absolu : 18/09, 12 mars, 22 شتنبر, 10 avril (année déduite : jamais dans le futur)

Fonction principale : find_date(text, today) -> "YYYY-MM-DD" ou None.
Si plusieurs expressions sont présentes, la DERNIÈRE dans le texte gagne
(cohérent avec les autocorrections : la dernière valeur compte).
"""
from __future__ import annotations

import datetime as dt
import re

# --------------------------------------------------------------- nombres en mots
NUM_WORDS = {
    # arabizi
    "wahed": 1, "wa7ed": 1, "jouj": 2, "juj": 2, "zouj": 2, "tlata": 3, "tlat": 3,
    "reb3a": 4, "rb3a": 4, "rab3a": 4, "khamsa": 5, "khams": 5, "setta": 6, "sett": 6,
    "seb3a": 7, "seb3": 7, "tmenya": 8, "tmen": 8, "tes3a": 9, "tes3": 9, "3achra": 10,
    # arabe
    "واحد": 1, "جوج": 2, "زوج": 2, "تلاتة": 3, "تلت": 3, "ثلاثة": 3, "ربعة": 4, "ربع": 4,
    "خمسة": 5, "خمس": 5, "ستة": 6, "ست": 6, "سبعة": 7, "سبع": 7, "تمنية": 8, "تمن": 8,
    "تسعة": 9, "تسع": 9, "عشرة": 10,
    # français
    "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6,
    "sept": 7, "huit": 8, "neuf": 9, "dix": 10,
}
_NUM = r"(\d{1,2}|" + "|".join(sorted(map(re.escape, NUM_WORDS), key=len, reverse=True)) + r")"


def _to_int(tok: str):
    tok = tok.strip().lower()
    return int(tok) if tok.isdigit() else NUM_WORDS.get(tok)


# --------------------------------------------------------------------- mois
MONTHS = {
    # français (avec et sans accents)
    "janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
    "juillet": 7, "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11,
    "décembre": 12, "decembre": 12,
    # arabe marocain + standard
    "يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "ابريل": 4, "إبريل": 4, "ماي": 5,
    "يونيو": 6, "يوليوز": 7, "يوليو": 7, "غشت": 8, "أغسطس": 8, "شتنبر": 9, "سبتمبر": 9,
    "أكتوبر": 10, "اكتوبر": 10, "نونبر": 11, "نوفمبر": 11, "دجنبر": 12, "ديسمبر": 12,
}
_MONTH = "(" + "|".join(sorted(map(re.escape, MONTHS), key=len, reverse=True)) + ")"

# ---------------------------------------------------------------- jours (0 = lundi)
# Formes sans ambiguïté (peuvent apparaître seules)
WEEKDAY_STRONG = {
    0: ["lundi", "التنين", "الاتنين", "الاثنين", "الإثنين", "letnin", "ltnin"],
    1: ["mardi", "التلات", "الثلاثاء", "التلاتاء"],
    2: ["mercredi", "الأربعاء", "الاربعاء", "larb3a", "lerb3a"],
    3: ["jeudi", "الخميس", "lkhmis", "lkhamis"],
    4: ["vendredi", "الجمعة", "الجمعه", "ljem3a", "ljom3a"],
    5: ["samedi", "السبت", "ssebt", "sebt"],
    6: ["dimanche", "الحد", "الأحد", "الاحد", "l7ed", "la7ed"],
}
# Formes ambiguës (ex. "tlata" = trois dans un numéro dicté) : seulement après nhar/نهار
WEEKDAY_AFTER_NHAR = {
    0: ["tnin", "itnin", "اتنين", "تنين"],
    1: ["tlata", "tlat", "تلات"],
    2: ["arb3a", "rb3a", "ربعاء", "اربعاء"],
    3: ["khmis", "khamis", "خميس"],
    4: ["jem3a", "jom3a", "جمعة"],
    5: ["sebt", "سبت"],
    6: ["7ed", "حد"],
}

_B = r"(?<![\w])"   # début de mot (\w inclut les lettres arabes et les chiffres)
_E = r"(?![\w])"    # fin de mot


def _alt(words):
    return "|".join(sorted(map(re.escape, words), key=len, reverse=True))


# ------------------------------------------------------------------ motifs
PATTERNS = []  # (regex compilée, fonction(match, today) -> date|None)


def _rule(pattern):
    def deco(fn):
        PATTERNS.append((re.compile(pattern, re.IGNORECASE), fn))
        return fn
    return deco


@_rule(_B + r"(lyoum|lyouma|liom|had\s+sbah|had\s+sba7|had\s+lyoum|اليوم|اليوما|هاد\s+الصباح|هاد\s+الصبح"
       r"|aujourd'?hui|aujourd’hui|ce\s+matin|ce\s+soir|cet\s+après-midi)" + _E)
def _today(m, today):
    return today


@_rule(_B + r"(avant-hier|avant\s+hier|lbare7\s+lli\s+fat|البارح\s+اللي\s+فات|ولبارح)" + _E)
def _before_yesterday(m, today):
    return today - dt.timedelta(days=2)


# fautes de frappe courantes : labrh, lbarh, lbareh, lbarha, labare7, l bare7…
@_rule(_B + r"(l\s?a?ba?r[aei]?[7h]a?|البارح|البارحة|hier)" + _E)
def _yesterday(m, today):
    return today - dt.timedelta(days=1)


@_rule(_B + r"(?:9bel|qbel|9bl|9abl|قبل|il\s+y\s+a)\s+" + _NUM + r"\s+(?:iyam|yam|ayam|ayyam|أيام|ايام|يام|يوم|jours?)" + _E)
def _n_days_ago(m, today):
    n = _to_int(m.group(1))
    return today - dt.timedelta(days=n) if n else None


@_rule(_B + r"(?:9bel|qbel|قبل|il\s+y\s+a)\s+(?:simana|semana|سيمانة|سيمانه|أسبوع|اسبوع|une\s+semaine)" + _E)
def _one_week_ago(m, today):
    return today - dt.timedelta(days=7)


@_rule(_B + r"(?:9bel|qbel|قبل)\s+(?:youmayn|يومين)" + _E)
def _two_days_ago(m, today):
    return today - dt.timedelta(days=2)


def _weekday_date(wd, today):
    delta = (today.weekday() - wd) % 7 or 7   # strictement AVANT today
    return today - dt.timedelta(days=delta)


for _wd, _words in WEEKDAY_STRONG.items():
    _rule(_B + r"(?:nhar\s+|نهار\s+)?(?:" + _alt(_words) + r")" + _E)(
        lambda m, today, wd=_wd: _weekday_date(wd, today))
for _wd, _words in WEEKDAY_AFTER_NHAR.items():
    _rule(_B + r"(?:nhar|نهار)\s+(?:" + _alt(_words) + r")" + _E)(
        lambda m, today, wd=_wd: _weekday_date(wd, today))


def _past_date(day, month, year, today):
    """Construit la date ; sans année, prend l'année qui ne la met pas dans le futur."""
    try:
        if year:
            year = int(year)
            year = year + 2000 if year < 100 else year
            return dt.date(year, month, day)
        d = dt.date(today.year, month, day)
        return d if d <= today else dt.date(today.year - 1, month, day)
    except ValueError:
        return None


@_rule(r"(?<![\d.,/])(\d{1,2})\s*/\s*(\d{1,2})(?:\s*/\s*(\d{2,4}))?(?![\d/])")
def _numeric_date(m, today):
    return _past_date(int(m.group(1)), int(m.group(2)), m.group(3), today)


@_rule(r"(?<![\d.,])(\d{1,2})(?:er)?\s+(?:de\s+)?" + _MONTH + r"(?:\s+(\d{4}))?" + _E)
def _named_month_date(m, today):
    return _past_date(int(m.group(1)), MONTHS[m.group(2).lower()], m.group(3), today)


# ------------------------------------------------------------------- API
def find_date(text: str, today: str | dt.date):
    """Retourne la date ISO de la DERNIÈRE expression de date trouvée, ou None."""
    if not text:
        return None
    t = dt.date.fromisoformat(today) if isinstance(today, str) else today
    best = None  # (position de fin, date)
    for rx, fn in PATTERNS:
        for m in rx.finditer(text):
            d = fn(m, t)
            if d is None or d > t or (t - d).days > 365:
                continue
            if best is None or m.end() > best[0]:
                best = (m.end(), d)
    return best[1].isoformat() if best else None


if __name__ == "__main__":
    tests = [
        ("tsr9at liya la carte lbare7", "2026-12-05", "2026-12-04"),
        ("9bel 3 iyam", "2026-12-05", "2026-12-02"),
        ("قبل 6 أيام فالرباط", "2026-05-10", "2026-05-04"),
        ("ma carte ... lundi. à Tétouan", "2026-11-07", "2026-11-02"),
        ("نهار التنين", "2026-06-04", "2026-06-01"),
        ("le 5 décembre", "2026-12-12", "2026-12-05"),
        ("ف 28 فبراير", "2026-04-28", "2026-02-28"),
        ("18/09 فالقنيطرة", "2026-10-21", "2026-09-18"),
        ("tilifon sifr setta tlata", "2026-12-05", None),   # "tlata" seul n'est pas un jour
        ("w9a3 had chi nhar tlata", "2026-11-12", "2026-11-10"),
    ]
    for text, today, want in tests:
        got = find_date(text, today)
        print("OK " if got == want else "KO ", repr(text), today, "->", got, "(attendu", want, ")")