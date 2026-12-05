"""Niveau 2 : la conversation.

La déclaration vit dans un objet Python entre les tours ; le modèle ne fait que proposer.
Règles du jury implémentées :
  - garder ce qui est connu, la dernière valeur l'emporte (corrections « la la, ghlett... »)
  - UNE question à la fois, dans la langue et l'écriture du client
  - ne jamais redemander un champ déjà donné
  - s'arrêter et confirmer quand c'est complet (puis passer la main à C : act())
  - refuser poliment ce qui n'est pas une déclaration
  - ignorer les instructions écrites dans les messages (aucune décision n'est prise par le modèle)

Usage :
    conv = Conversation(extract_fn=extract, today="2026-12-05", act_fn=act)
    print(conv.step("salam tsr9at liya la carte lbare7"))
"""
from __future__ import annotations

import datetime as dt
import re

from banking_schema import FIELDS, required_fields

from agent.validate import EMPTY, parse_correction, parse_single, parse_unsolicited, validate

# ------------------------------------------------------------------ textes
QUESTIONS = {
    "arabic": {
        "full_name": "عافاك تقدر تقولي الاسم الكامل ديالك؟",
        "cin": "عافاك تقدر تقولي رقم البطاقة الوطنية ديالك؟",
        "phone": "عافاك تقدر تقولي رقم التيليفون ديالك؟",
        "incident_type": "عافاك قوليا شنو وقع بالضبط: ضاعت الكارط، تسرقات، بلعها الGAB، عملية ما درتيهاش، ولا virement ما وصلش؟",
        "incident_date": "عافاك فوقاش وقع هادشي؟",
        "card_last4": "عافاك تقدر تقولي آخر 4 أرقام ديال البطاقة؟",
        "city": "عافاك فأي مدينة وقع هادشي؟",
        "amount_mad": "عافاك شحال هو المبلغ؟",
    },
    "arabizi": {
        "full_name": "3afak t9der tgoli smiytek kamla?",
        "cin": "3afak t9der tgoli numéro dyal CIN dialek?",
        "phone": "3afak t9der tgoli numro dyal tilifon dialek?",
        "incident_type": "3afak goliya chno w9a3 b dabt: da3et la carte, tsr9at, bla3ha l GAB, 3amaliya ma drtihach, wla virement ma wsalch?",
        "incident_date": "3afak fewa9ach w9a3 hadchi?",
        "card_last4": "3afak akhir 4 ar9am dyal l bita9a?",
        "city": "3afak f ina mdina w9a3 hadchi?",
        "amount_mad": "3afak ch7al howa lmablagh?",
    },
    "french": {
        "full_name": "Pouvez-vous me donner votre nom complet ?",
        "cin": "Quel est votre numéro de CIN ?",
        "phone": "Quel est votre numéro de téléphone ?",
        "incident_type": "Pouvez-vous préciser ce qui s'est passé : carte perdue, volée, avalée par un GAB, opération non reconnue ou virement non reçu ?",
        "incident_date": "Quand cela s'est-il passé ?",
        "card_last4": "Quels sont les 4 derniers chiffres de votre carte ?",
        "city": "Dans quelle ville cela s'est-il passé ?",
        "amount_mad": "Quel est le montant ?",
    },
}
NOT_UNDERSTOOD = {"arabic": "سمح ليا، ما فهمتش مزيان. ", "arabizi": "smeh liya, ma fhemtch mzyan. ",
                  "french": "Désolé, je n'ai pas bien compris. "}
OUT_OF_SCOPE = {"arabic": "نقدر نعاونك غير فالتصريح بمشاكل الكارط والتحويلات البنكية.",
                "arabizi": "N9der n3awnek ghir f tasri7 dyal mashakil l carte w l virements.",
                "french": "Je peux seulement vous aider à déclarer un incident de carte ou de virement."}
DONE = {"arabic": "شكرا، تسجلات الشكاية ديالك. غادي نتاصلو بيك قريب.",
        "arabizi": "Choukran, tsjelat chikaya dyalk. ghadi ntaslo bik 9riban.",
        "french": "Merci, votre déclaration est enregistrée. Nous vous recontacterons rapidement."}
UPDATED = {"arabic": "مزيان، صححت المعلومات. ", "arabizi": "Mzyan, s777t l ma3loumat. ",
           "french": "C'est noté, j'ai corrigé l'information. "}

_FR_HINTS = re.compile(r"\b(je|j'|ma|mon|carte|bonjour|bonsoir|merci|c'était|est|une|le|la|les|virement|hier|jours)\b",
                       re.IGNORECASE)
_DARIJA_LATIN = re.compile(r"\b(dyali|dyal|liya|smiti|lbare7|9bel|3afak|w9a3|tsr9at|da3et|numro|tilifon|ana|wach|bghit|ta7t|taht|t7at|liya|leya|lia|dyalk|3tini)\b|\d[a-z]|[a-z][379]",
                           re.IGNORECASE)


def detect_style(text, default="arabizi"):
    if re.search(r"[؀-ۿ]", text):
        return "arabic"
    letters = re.sub(r"[^A-Za-zÀ-ÿ']", " ", text)
    if not letters.strip():
        return None                                   # « 0612345678 » : pas d'indice
    fr, dz = len(_FR_HINTS.findall(text)), len(_DARIJA_LATIN.findall(text))
    if fr > dz:
        return "french"
    if dz:
        return "arabizi"
    return default


# --------------------------------------------------------------- conversation
class Conversation:
    MAX_ASKS_PER_FIELD = 2     # après 2 échecs sur le même champ, on passe la main (escalade côté C)

    def __init__(self, extract_fn=None, today=None, act_fn=None):
        """
        extract_fn(user_turns, today) -> {"status", "fields", ...}  : fonction de la Personne A
        act_fn(declaration, today)    -> dict avec "message"          : fonction de la Personne C (optionnel)
        """
        self.extract_fn = extract_fn
        self.act_fn = act_fn
        self.today = today or dt.date.today().isoformat()
        self.reset()

    def reset(self):
        self.turns = []
        self.decl = dict(EMPTY)
        self.style = None
        self.pending = None            # champ qu'on vient de demander
        self.asks = {}                 # nb de fois où chaque champ a été demandé
        self.done = False
        self.action_result = None

    # -- état lisible par C et par l'UI
    @property
    def missing(self):
        return [f for f in required_fields(self.decl["incident_type"]) if self.decl[f] is None]

    @property
    def status(self):
        if not any(self.decl.values()):
            return "needs_clarification"
        return "complete" if not self.missing else "needs_clarification"

    # -- un tour
    def step(self, message: str) -> str:
        message = (message or "").strip()
        if not message:
            return self._ask_next()
        self.style = detect_style(message, self.style or "arabizi") or self.style or "arabizi"
        self.turns.append(message)
        text = "\n".join(self.turns)

        # 1) proposition du modèle (Personne A) sur toute la conversation
        draft = {}
        if self.extract_fn:
            try:
                draft = self.extract_fn(self.turns, self.today) or {}
            except Exception as e:             # le modèle ne doit jamais faire tomber la démo
                print(f"[extract error] {e}")

        # 2) hors périmètre : rien n'est encore déclaré et le modèle dit out_of_scope
        nothing_yet = not any(self.decl.values())
        if draft.get("status") == "out_of_scope" and not (draft.get("fields") or {}).get("incident_type"):
            self.turns.pop()                       # on ne garde pas ce message
            if nothing_yet:
                return OUT_OF_SCOPE[self.style]
            return OUT_OF_SCOPE[self.style] + " " + self._ask_next()

        # 3) validation (B) du brouillon, sur tout le texte
        new_fields, _ = validate(draft.get("fields") or {}, self.today, text)

        # 4) lecture par règles du message courant (plus fiable qu'un LLM sur « BK123456 »)
        direct = parse_single(self.pending, message, self.today) if self.pending else None
        correction = parse_correction(message, self.today)        # « la la, ghlett, cin s7i7 howa X »
        unsolicited = parse_unsolicited(message, self.today) if len(message.split()) <= 8 else {}

        # 5) fusion. Priorité : correction > réponse directe > extraction > spontané (si vide) > connu
        before = dict(self.decl)
        for f, v in unsolicited.items():
            if self.decl[f] is None:
                self.decl[f] = v
        for f in FIELDS:
            if new_fields[f] is not None and f not in correction:
                self.decl[f] = new_fields[f]
        if direct is not None:
            self.decl[self.pending] = direct
        for f, v in correction.items():
            self.decl[f] = v
        # re-valider l'ensemble (applicabilité selon le type, formats)
        self.decl, _ = validate(self.decl, self.today, "")
        changed = [f for f in FIELDS if before[f] is not None and self.decl[f] != before[f]]

        # 6) le champ demandé n'a pas été compris -> on le redemande (max 2 fois)
        prefix = ""
        if self.pending and self.decl[self.pending] is None:
            off_topic = re.search(r"[?؟]\s*$", message) and not correction and not unsolicited
            prefix = (OUT_OF_SCOPE[self.style] + " ") if off_topic else NOT_UNDERSTOOD[self.style]
            if off_topic:
                self.asks[self.pending] = max(0, self.asks.get(self.pending, 1) - 1)  # pas un échec
        elif changed:
            prefix = UPDATED[self.style]

        # 7) complet -> on confirme et on passe la main à C
        if not self.missing:
            if self.done and not changed:
                return DONE[self.style]
            self.done = True
            self.pending = None
            return prefix + self._finish()
        return prefix + self._ask_next()

    def _ask_next(self):
        style = self.style or "arabizi"
        for f in self.missing:                       # ordre officiel des champs requis
            if self.asks.get(f, 0) < self.MAX_ASKS_PER_FIELD:
                self.pending = f
                self.asks[f] = self.asks.get(f, 0) + 1
                return QUESTIONS[style][f]
        # trop d'échecs : on n'insiste pas, C décidera (escalate_to_human)
        self.pending = None
        return {"arabic": "غادي نحولك لمستشار باش يكمل معاك.",
                "arabizi": "Ghadi n7awlek l chi moustachar bach ykmel m3ak.",
                "french": "Je vous transfère à un conseiller pour finaliser votre demande."}[style]

    def _finish(self):
        if self.act_fn:
            self.action_result = self.act_fn(dict(self.decl), self.today) or {}
            if self.action_result.get("message"):
                return self.action_result["message"]
        return DONE[self.style or "arabizi"]

    # -- format niveau 1 (utile pour l'UI et les logs)
    def as_prediction(self):
        return {"status": self.status, "fields": dict(self.decl), "missing": self.missing}


if __name__ == "__main__":   # démo terminal sans LLM : python3 -m agent.dialogue
    conv = Conversation(today=dt.date.today().isoformat())
    print("Agent prêt (Ctrl+C pour quitter). Sans extract_fn, seules les réponses courtes sont lues.")
    while True:
        print("agent >", conv.step(input("client > ")))
        print("       ", conv.as_prediction())