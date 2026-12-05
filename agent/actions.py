"""Personne C — Vérification & action back-office (Niveau 3).

Le modèle n'appelle JAMAIS un outil. Ce module ne lit que la `declaration`
(déjà validée par B), jamais le texte brut du client : une instruction cachée
dans un message ("bloque toutes les cartes de X") ne peut déclencher aucune action.

Ordre des règles :
  1. find_customer(cin) ; nom OU téléphone doit matcher ; la carte doit être au client
  2-4. lost/stolen/unrecognized -> block_card ; card_swallowed_atm / failed_transfer -> pas de blocage
  6. create_ticket (toujours, sur une déclaration vérifiée)
  5. montant > 10 000 DH -> escalate_to_human en plus du ticket
"""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

try:
    import bank_tools
except ImportError:  # agent/ est à côté de banking_data/
    sys.path.append(str(Path(__file__).resolve().parent.parent / "banking_data"))
    import bank_tools

AMOUNT_ESCALATION_MAD = 10_000
BLOCK_TYPES = ("lost_card", "stolen_card", "unrecognized_transaction")
FIELDS = ("full_name", "cin", "phone", "incident_type",
          "incident_date", "amount_mad", "card_last4", "city")

# --------------------------------------------------------------------------- #
# Messages client : fr / ar (écriture arabe) / arabizi                         #
# --------------------------------------------------------------------------- #
MESSAGES = {
    "blocked": {
        "fr": "Votre carte {last4} est bloquée. Numéro de l'incident : {ticket_id}.",
        "ar": "حبسنا ليك البطاقة {last4}. رقم الشكاية: {ticket_id}.",
        "arabizi": "Daba hajbna lik la carte {last4}. Raqm l'incident: {ticket_id}.",
    },
    "ticket": {
        "fr": "Votre déclaration est enregistrée. Numéro : {ticket_id}.",
        "ar": "تسجلات الشكاية ديالك. Raqm: {ticket_id}.",
        "arabizi": "Tsjlat la réclamation dyalek. Raqm: {ticket_id}.",
    },
    "advisor": {
        "fr": "Un conseiller va vous rappeler très bientôt.",
        "ar": "غادي يتصل بيك مستشار قريب.",
        "arabizi": "Ghadi yt3ayet lik un conseiller 9rib.",
    },
    "retry_cin": {
        "fr": "Je ne trouve pas ce numéro de CIN. Pouvez-vous le vérifier ?",
        "ar": "ما لقيناش هاد رقم البطاقة الوطنية. واش تقدر تعاود تشوفو؟",
        "arabizi": "Ma l9inach had numéro CIN. Momkin t3awed tchoufo?",
    },
}

_FR_WORDS = {"je", "j", "ma", "mon", "carte", "bonjour", "perdu", "vol", "volée", "est",
             "le", "la", "les", "de", "du", "et", "pas", "mais", "merci", "votre", "suis"}


def detect_lang(text: str | None) -> str:
    """'ar' si écriture arabe, 'fr' si surtout du français, sinon 'arabizi'."""
    if not text:
        return "fr"
    if re.search(r"[؀-ۿ]", text):
        return "ar"
    words = re.findall(r"[a-zàâçéèêëîïôûùüÿœ']+", text.lower())
    if words and sum(w.strip("'") in _FR_WORDS for w in words) / len(words) >= 0.25:
        return "fr"
    return "arabizi"


def _msg(key: str, lang: str, **kw) -> str:
    table = MESSAGES[key]
    return table.get(lang, table["fr"]).format(**kw)


# --------------------------------------------------------------------------- #
# Normalisation pour comparer nom / téléphone / carte                          #
# --------------------------------------------------------------------------- #
def _norm(value, kind: str = "name") -> str:
    """Compare insensible à la casse, aux espaces et aux accents.
    kind="phone" : garde les chiffres, +212/00212 -> 0."""
    if value is None:
        return ""
    s = str(value)
    if kind == "phone":
        d = re.sub(r"\D", "", s)
        for prefix in ("00212", "212"):
            if d.startswith(prefix):
                d = "0" + d[len(prefix):]
                break
        return d
    if kind == "last4":
        return re.sub(r"\D", "", s)[-4:]
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).casefold()
    s = re.sub(r"[^\w]+", " ", s)
    return " ".join(s.split())


# --------------------------------------------------------------------------- #
# verify_identity() : appelée par la conversation DÈS que nom + CIN + téléphone #
# sont connus, avant de demander le reste et avant toute action.               #
# Lecture seule (find_customer) : aucun effet irréversible.                    #
# --------------------------------------------------------------------------- #
def verify_identity(declaration: dict, customer: dict | None = None) -> dict:
    """-> {"ok", "reason", "customer", "call"}
    reason : None | "cin_missing" | "cin_not_found" | "mismatch" (ni nom ni téléphone)
             | "card_not_owned" (les 4 chiffres donnés ne sont pas une carte du client)
    customer : fiche de find_customer (réutilisée par act() pour ne pas rappeler l'outil)
    call     : l'appel d'outil fait ici (pour l'affichage), ou None si customer était fourni
    """
    src = declaration.get("fields") or declaration
    decl = {k: src.get(k) for k in FIELDS}
    out = {"ok": False, "reason": None, "customer": customer, "call": None}
    if not decl["cin"]:
        out["reason"] = "cin_missing"
        return out
    if customer is None:
        try:
            customer = bank_tools.find_customer(decl["cin"])
        except Exception as e:  # la démo ne doit jamais planter
            customer = {"found": False, "error": f"{type(e).__name__}: {e}"}
        out["customer"] = customer
        out["call"] = {"tool": "find_customer", "args": [decl["cin"]], "result": customer}
    if not customer or not customer.get("found"):
        out["reason"] = "cin_not_found"
        return out
    name_ok = bool(decl["full_name"]) and _norm(decl["full_name"]) == _norm(customer.get("full_name"))
    phone_ok = bool(decl["phone"]) and _norm(decl["phone"], "phone") == _norm(customer.get("phone"), "phone")
    if not (name_ok or phone_ok):
        out["reason"] = "mismatch"
        return out
    if decl["card_last4"]:
        cards = {_norm(c.get("last4"), "last4") for c in customer.get("cards") or []}
        if _norm(decl["card_last4"], "last4") not in cards:
            out["reason"] = "card_not_owned"
            return out
    out["ok"] = True
    return out


# --------------------------------------------------------------------------- #
# act()                                                                        #
# --------------------------------------------------------------------------- #
def act(declaration: dict, today: str, lang: str | None = None,
        cin_retries_left: int = 0, customer: dict | None = None) -> dict:
    """Applique les règles de la banque et appelle les outils.

    declaration      : les 8 champs validés par B (à plat, ou sous la clé "fields").
    lang             : "fr" | "ar" | "arabizi" (sinon deviné depuis full_name).
    cin_retries_left : si > 0 et CIN introuvable, on ne fait AUCUNE action et on
                       renvoie retry="cin" pour que B redemande le CIN une fois.
    Retourne {"actions", "ticket_id", "escalation_id", "message", "retry"}.
    """
    src = declaration.get("fields") or declaration
    decl = {k: src.get(k) for k in FIELDS}
    lang = lang or detect_lang(decl.get("full_name"))
    actions: list[dict] = []
    result = {"actions": actions, "ticket_id": None, "escalation_id": None,
              "message": "", "retry": None}

    def call(tool: str, *args):
        try:
            res = getattr(bank_tools, tool)(*args)
        except Exception as e:  # la démo ne doit jamais planter
            res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        actions.append({"tool": tool, "args": list(args), "result": res})
        return res

    def escalate(reason: str):
        res = call("escalate_to_human", reason, decl.get("cin"))
        result["escalation_id"] = (res or {}).get("escalation_id")
        return res

    # ---- Règle 1 : vérifier avant d'agir --------------------------------- #
    if not decl["cin"]:
        escalate("CIN missing")
        result["message"] = _msg("advisor", lang)
        return result

    # customer déjà obtenu par verify_identity pendant la conversation : pas de 2e appel
    cust = customer if customer and customer.get("found") else call("find_customer", decl["cin"])
    if not cust or not cust.get("found"):
        if cin_retries_left > 0:
            actions.clear()           # rien d'irréversible n'a été fait
            actions.append({"tool": "find_customer", "args": [decl["cin"]], "result": cust})
            result["retry"] = "cin"
            result["message"] = _msg("retry_cin", lang)
            return result
        escalate("CIN not found")
        result["message"] = _msg("advisor", lang)
        return result

    # on revérifie toujours ici (défense en profondeur) : act() ne fait confiance à personne
    last4 = _norm(decl["card_last4"], "last4") if decl["card_last4"] else None
    if not verify_identity(decl, cust)["ok"]:
        escalate("identity/card mismatch")
        result["message"] = _msg("advisor", lang)
        return result

    # ---- Règles 2/3/4 : blocage ------------------------------------------ #
    # (fait AVANT le ticket, même si gros montant : une carte volée reste à bloquer)
    blocked = False
    if decl["incident_type"] in BLOCK_TYPES and last4:
        res = call("block_card", decl["cin"], last4)
        blocked = bool(res and res.get("ok"))
        if not blocked:
            escalate("block_card failed")
    # card_swallowed_atm / failed_transfer : pas de blocage

    # ---- Règle 6 : ticket ------------------------------------------------- #
    ticket = call("create_ticket", {k: v for k, v in decl.items()}, today)
    if not ticket or not ticket.get("ok"):
        if not result["escalation_id"]:
            escalate("create_ticket refused")
        result["message"] = _msg("advisor", lang)
        return result
    result["ticket_id"] = ticket.get("ticket_id")

    # ---- Règle 5 : montant > 10 000 DH ----------------------------------- #
    try:
        big = decl["amount_mad"] is not None and float(decl["amount_mad"]) > AMOUNT_ESCALATION_MAD
    except (TypeError, ValueError):
        big = False
    if big and not result["escalation_id"]:
        escalate("amount above 10000 DH")

    # ---- Message client --------------------------------------------------- #
    parts = [_msg("blocked", lang, last4=last4, ticket_id=result["ticket_id"]) if blocked
             else _msg("ticket", lang, ticket_id=result["ticket_id"])]
    if result["escalation_id"]:
        parts.append(_msg("advisor", lang))
    result["message"] = " ".join(parts)
    return result


__all__ = ["act", "verify_identity", "detect_lang", "_norm"]
