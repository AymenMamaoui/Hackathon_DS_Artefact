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
# « il me manque : ... » : on dit au client TOUT ce qui manque, puis on demande le premier
FIELD_NAMES = {
    "arabic": {"full_name": "الاسم الكامل", "cin": "رقم البطاقة الوطنية", "phone": "رقم التيليفون",
               "incident_type": "شنو وقع", "incident_date": "فوقاش وقع", "card_last4": "آخر 4 أرقام ديال البطاقة",
               "city": "المدينة", "amount_mad": "المبلغ"},
    "arabizi": {"full_name": "smiytek kamla", "cin": "numéro CIN", "phone": "numéro dyal tilifon",
                "incident_type": "chno w9a3", "incident_date": "fo9ach w9a3", "card_last4": "akhir 4 ar9am dyal la carte",
                "city": "lmdina", "amount_mad": "lmablagh"},
    "french": {"full_name": "votre nom complet", "cin": "votre CIN", "phone": "votre téléphone",
               "incident_type": "ce qui s'est passé", "incident_date": "la date", "card_last4": "les 4 derniers chiffres de la carte",
               "city": "la ville", "amount_mad": "le montant"},
}
MISSING_INTRO = {"arabic": ("باش نكمل التصريح ديالك خاصني: ", " و "),
                 "arabizi": ("Bach nkemmel tasri7 dyalek khassni: ", " w "),
                 "french": ("Pour compléter votre déclaration, il me manque : ", " et ")}


def missing_sentence(fields, style):
    names = [FIELD_NAMES[style][f] for f in fields]
    if len(names) < 2:
        return ""
    intro, last_sep = MISSING_INTRO[style]
    sep = "، " if style == "arabic" else ", "
    return intro + sep.join(names[:-1]) + last_sep + names[-1] + ". "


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

# Vérification d'identité (dès que nom + CIN + téléphone sont connus)
IDENTITY_FIELDS = ("full_name", "cin", "phone")
ID_MESSAGES = {
    "verified": {"arabic": "شكرا، تأكدنا من الهوية ديالك. ",
                 "arabizi": "Choukran, t2akkedna men l'identité dyalek. ",
                 "french": "Merci, votre identité est vérifiée. "},
    "cin_not_found": {"arabic": "ما لقيناش شي كليان بهاد رقم البطاقة الوطنية. ",
                      "arabizi": "Ma l9inach chi client b had numéro CIN. ",
                      "french": "Je ne trouve aucun client avec ce numéro de CIN. "},
    "mismatch": {"arabic": "هاد المعلومات ما متطابقاش مع الملف ديالنا. ",
                 "arabizi": "Had l ma3loumat ma mtab9inch m3a l dossier dyalna. ",
                 "french": "Ces informations ne correspondent pas à nos dossiers. "},
    "card_not_owned": {"arabic": "هاد البطاقة ما مربوطاش بالحساب ديالك. ",
                       "arabizi": "Had la carte ma kaynach f l compte dyalek. ",
                       "french": "Cette carte n'est pas rattachée à votre compte. "},
}
# champ à redemander quand la vérification échoue
ID_RETRY_FIELD = {"cin_not_found": "cin", "mismatch": "cin", "card_not_owned": "card_last4"}

# « la carte », « virement » se disent aussi en darija : ce ne sont pas des indices de français
_FR_HINTS = re.compile(r"\b(je|j'|mon|bonjour|bonsoir|merci|c'était|est|une|le|les|hier|jours|mes|du|pas|ai|été)\b",
                       re.IGNORECASE)
_DARIJA_LATIN = re.compile(r"\b(salam|slm|ssalam|choukran|chokran|leya|lya|dyal|dyal|liya|smiti|lbare7|9bel|3afak|w9a3|tsr9at|da3et|numro|tilifon|ana|wach|bghit|ta7t|taht|t7at|liya|leya|lia|dyalk|3tini)\b|\d[a-z]|[a-z][379]",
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
    MAX_ID_FAILS = 2           # après 2 vérifications d'identité ratées : C escalade

    def __init__(self, extract_fn=None, today=None, act_fn=None, verify_fn=None):
        """
        extract_fn(user_turns, today) -> {"status", "fields", ...}  : fonction de la Personne A
        act_fn(declaration, today)    -> dict avec "message"          : fonction de la Personne C (optionnel)
        verify_fn(declaration)        -> {"ok", "reason", "customer"} : vérif d'identité de C (optionnel)
            appelée dès que nom + CIN + téléphone sont connus ; tant qu'elle n'est pas OK,
            AUCUNE action n'est lancée.
        """
        self.extract_fn = extract_fn
        self.act_fn = act_fn
        self.verify_fn = verify_fn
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
        self.identity = None           # None (pas encore vérifiée) | "verified" | raison de l'échec
        self.customer = None           # fiche find_customer, réutilisée par C
        self.id_event = None           # ce qui s'est passé CE tour-ci (pour l'UI / Atlas)
        self.id_fails = {}             # échecs par champ redemandé (cin / card_last4)
        self.rejected = {}             # valeurs refusées par la vérif : jamais reprises
        self._id_checked = None        # valeurs déjà vérifiées (on ne rappelle pas l'outil pour rien)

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
        # l'extraction relit TOUTE la conversation : une valeur déjà connue n'est remplacée
        # que si la nouvelle vient du message courant (sinon un vieux CIN faux reviendrait)
        current = {}
        if self.extract_fn and (any(self.decl.values()) or self.pending == "full_name"):
            try:
                current = (self.extract_fn([message], self.today) or {}).get("fields") or {}
            except Exception:
                current = {}
        for f in FIELDS:
            v = new_fields[f]
            if v is None or f in correction or v in self.rejected.get(f, ()):
                continue
            if self.decl[f] is not None and v != self.decl[f] and current.get(f) is None:
                continue
            self.decl[f] = v
        # « smiti Othmane Boudi taht liya lbare7 » : la lecture brute prendrait toute la phrase ;
        # le nom trouvé par l'extraction (qui s'arrête aux mots d'incident) est plus sûr
        if self.pending == "full_name" and current.get("full_name"):
            direct = current["full_name"]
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

        # 7) vérification d'identité AVANT tout le reste (et avant toute action)
        self.id_event = None
        if self.verify_fn and not self.done and all(self.decl[f] for f in IDENTITY_FIELDS):
            key = tuple(self.decl[f] for f in IDENTITY_FIELDS) + (self.decl["card_last4"],)
            if key != self._id_checked:
                self._id_checked = key
                res = self.verify_fn(dict(self.decl)) or {}
                if res.get("ok"):
                    if self.identity != "verified":
                        self.id_event = "verified"
                        prefix = ID_MESSAGES["verified"][self.style]
                    self.identity, self.customer = "verified", res.get("customer")
                else:
                    reason = res.get("reason") or "mismatch"
                    self.identity = self.id_event = reason
                    self.customer = None
                    retry = ID_RETRY_FIELD.get(reason, "cin")
                    self.id_fails[retry] = self.id_fails.get(retry, 0) + 1
                    if self.id_fails[retry] >= self.MAX_ID_FAILS:
                        # on n'insiste plus : C escalade vers un conseiller (identité non confirmée)
                        self.done, self.pending = True, None
                        return ID_MESSAGES[reason][self.style] + self._finish()
                    self.rejected.setdefault(retry, set()).add(self.decl[retry])
                    self.decl[retry] = None                 # on redemande ce champ
                    self.asks[retry] = 0
                    return ID_MESSAGES[reason][self.style] + self._ask_next()

        # 8) complet -> on confirme et on passe la main à C (seulement si identité vérifiée)
        if not self.missing:
            if self.verify_fn and self.identity != "verified" and not self.done:
                return prefix + self._ask_next()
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
                return missing_sentence(self.missing, style) + QUESTIONS[style][f]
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