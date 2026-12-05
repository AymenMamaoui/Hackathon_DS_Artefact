"""Reponses courtes, une seule question, dans la langue et l'ecriture du client."""
from __future__ import annotations

ASK = {
    "full_name": {"arabic": "عافاك عطيني سميتك الكاملة.", "arabizi": "3afak 3tini smitek l kamla.",
                  "french": "Pourriez-vous me donner votre nom complet, s'il vous plaît ?"},
    "cin": {"arabic": "عافاك عطيني رقم البطاقة الوطنية ديالك (CIN).", "arabizi": "3afak 3tini ra9m dyal la carte nationale (CIN) dyalek.",
            "french": "Pourriez-vous me donner votre numéro de CIN ?"},
    "phone": {"arabic": "عافاك عطيني رقم التيليفون ديالك.", "arabizi": "3afak 3tini ra9m dyal tilifoun dyalek.",
              "french": "Pourriez-vous me donner votre numéro de téléphone ?"},
    "incident_type": {"arabic": "شنو وقع بالضبط؟ الكارط ضاعت، تسرقات، بلعاتها الآلة، عملية ما عرفتيهاش، ولا تحويل ما دازش؟",
                      "arabizi": "Chno w9e3 bdabt? Lcarte tlfat, tsr9at, bel3atha la machine, opération ma 3reftihach, wla virement ma dazch?",
                      "french": "Que s'est-il passé exactement : carte perdue, volée, avalée par le GAB, opération non reconnue ou virement échoué ?"},
    "incident_date": {"arabic": "إمتى وقع هادشي؟", "arabizi": "Imta w9e3 hadchi?",
                      "french": "À quelle date cela s'est-il produit ?"},
    "card_last4": {"arabic": "عافاك عطيني آخر 4 أرقام ديال الكارط.", "arabizi": "3afak 3tini akhir 4 ar9am dyal lcarte.",
                   "french": "Pourriez-vous me donner les 4 derniers chiffres de la carte ?"},
    "city": {"arabic": "فاينا مدينة وقع هادشي؟", "arabizi": "F ina mdina w9e3 hadchi?",
             "french": "Dans quelle ville cela s'est-il produit ?"},
    "amount_mad": {"arabic": "شحال هو المبلغ بالدرهم؟", "arabizi": "Ch7al howa lmontant b dirham?",
                   "french": "Quel est le montant concerné, en dirhams ?"},
}
DONE = {"arabic": "شكرا، التصريح ديالك كامل.", "arabizi": "Chokran, tasri7 dyalek kamel.",
        "french": "Merci, votre déclaration est complète."}
OOS = {"arabic": "سمح ليا، أنا كنعاون غير فالتصريح بمشاكل الكارط ولا التحويلات.",
       "arabizi": "Smeh lia, ana kan3awen ghir f tasri7 b machakil lcarte wla les virements.",
       "french": "Désolé, je peux uniquement vous aider à déclarer un incident de carte ou de virement."}


def make_reply(missing_field: str | None, style: str, oos: bool = False) -> str:
    style = style if style in ("arabic", "arabizi", "french") else "french"
    if oos:
        return OOS[style]
    if missing_field is None:
        return DONE[style]
    return ASK[missing_field][style]
