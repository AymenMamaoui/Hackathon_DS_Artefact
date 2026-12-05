"""Personne A : du texte brut vers un brouillon des 8 champs.

Contrat (consomme par B : agent.validate.postprocess et agent.dialogue.Conversation) :
    extract(user_turns: list[str], today: str) -> {"status", "fields", "missing", "reply"}

Moteur (agent/engine/) : le modele propose, le code verifie.
  1. extracteurs deterministes : CIN, telephone (y compris dicte en lettres), 4 chiffres, montant
     (formats 1.500 / 1 500 / 250,50, nombres en lettres darija/arabe/francais, soldes ignores),
     ville, date calculee depuis today, autocorrections "la la, ghlett...", injections ignorees
  2. classifieur TF-IDF + regression logistique (entraine sur train.jsonl) : incident_type / out_of_scope
  3. CRF entraine sur train.jsonl : full_name, dans n'importe quelle ecriture
  4. LLM local optionnel (USE_LLM=1, vLLM sur la T4) appele seulement si un champ requis manque ;
     chaque valeur proposee est re-verifiee contre le texte
Les modeles sont entraines au premier appel (~1 min) puis caches dans models.pkl.
"""
from __future__ import annotations

import os
from pathlib import Path

from agent.engine.pipeline import Extractor, finalize

_ROOT = Path(__file__).resolve().parents[1]
_EXTRACTOR = None


def _train_path() -> str:
    for p in (os.getenv("TRAIN_PATH"), "train.jsonl", str(_ROOT / "banking_data" / "train.jsonl"),
              "/workspace/banking_data/train.jsonl"):
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError("train.jsonl introuvable : definir TRAIN_PATH")


def get_extractor() -> Extractor:
    global _EXTRACTOR
    if _EXTRACTOR is None:
        from agent.engine.models import MODEL_PATH, load_models, train_models

        if MODEL_PATH.exists():
            models = load_models()
        else:
            from agent.engine.data import load

            models = train_models(load(_train_path()))
        llm = None
        if os.getenv("USE_LLM") == "1":
            from agent.engine.llm_extract import LLMExtractor

            llm = LLMExtractor()
        prefer = {x for x in os.getenv("PREFER_LLM", "").split(",") if x}
        _EXTRACTOR = Extractor(models, llm, prefer_llm=prefer)
    return _EXTRACTOR


def extract(user_turns: list[str], today: str) -> dict:
    turns = user_turns if isinstance(user_turns, list) else [str(user_turns)]
    text = "\n".join(t for t in turns if t)
    fields, oos, _ = get_extractor().fields(text, today)
    res = finalize(fields, text, oos)
    return {"status": res["status"], "fields": res["fields"], "missing": res["missing"], "reply": res["reply"]}
