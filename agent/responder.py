"""L'agent complet : A (regex) -> B (validation + dialogue) -> C (actions) -> Atlas (formulation).

    from agent.responder import Agent
    agent = Agent(today="2026-12-05")
    out = agent.step("ana othmane, ta7t liya la carte")
    out["reply"]   # texte envoyé au client
    out["state"]   # {"status", "fields", "missing"} : le JSON reçu par Atlas
    out["action"]  # résultat de act() si la déclaration vient d'être complétée, sinon None

Atlas-Chat est OPTIONNEL. Configuration par variables d'environnement :
    ATLAS_URL=http://localhost:8000   serveur compatible OpenAI (vLLM, llama.cpp…) -> /v1/chat/completions
    ATLAS_MODEL=MBZUAI-Paris/Atlas-Chat-2B
    ATLAS_LOCAL=1                     charge le modèle avec transformers (sans serveur)
Sans Atlas (ou si sa réponse est suspecte), on renvoie le message de B/C tel quel.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

from agent.actions import act, verify_identity
from agent.dialogue import Conversation
from agent.extract import extract
from agent.prompt import build_atlas_messages

STYLE_TO_LANG = {"arabic": "ar", "arabizi": "arabizi", "french": "fr"}


# --------------------------------------------------------------------------- #
# Atlas-Chat                                                                   #
# --------------------------------------------------------------------------- #
class AtlasResponder:
    def __init__(self, url=None, model="MBZUAI-Paris/Atlas-Chat-2B", local=False, timeout=30):
        self.url, self.model, self.local, self.timeout = url, model, local, timeout
        self._pipe = None

    @classmethod
    def from_env(cls):
        url = os.environ.get("ATLAS_URL")
        local = os.environ.get("ATLAS_LOCAL") == "1"
        if not url and not local:
            return None
        return cls(url=url, model=os.environ.get("ATLAS_MODEL", "MBZUAI-Paris/Atlas-Chat-2B"), local=local)

    def generate(self, messages: list[dict]) -> str | None:
        try:
            if self.url:
                body = json.dumps({"model": self.model, "messages": messages,
                                   "temperature": 0.3, "max_tokens": 160}).encode()
                req = urllib.request.Request(self.url.rstrip("/") + "/v1/chat/completions", data=body,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)["choices"][0]["message"]["content"].strip()
            if self._pipe is None:
                from transformers import pipeline
                self._pipe = pipeline("text-generation", model=self.model, device_map="auto")
            out = self._pipe(messages, max_new_tokens=160, do_sample=False)
            return out[0]["generated_text"][-1]["content"].strip()
        except Exception as e:  # Atlas ne doit jamais faire tomber la démo
            print(f"[atlas error] {type(e).__name__}: {e}")
            return None


def safe_reply(reply: str | None, template: str, allowed_text: str) -> str:
    """Garde-fou : la réponse d'Atlas est rejetée si elle invente un chiffre ou perd un numéro."""
    if not reply or len(reply) > 500 or reply.lstrip().startswith("{"):
        return template
    for ref in re.findall(r"\b(?:INC|ESC)-\d+\b", template):
        if ref not in reply:
            return template                                  # numéro de ticket perdu
    for num in re.findall(r"\d{2,}", reply):
        if num not in allowed_text:
            return template                                  # chiffre inventé
    return reply


# --------------------------------------------------------------------------- #
# Agent                                                                        #
# --------------------------------------------------------------------------- #
class Agent:
    def __init__(self, today: str, responder: AtlasResponder | None = None, use_atlas: bool = True):
        self.today = today
        self.responder = responder if responder is not None else (AtlasResponder.from_env() if use_atlas else None)
        self.reset()

    def reset(self):
        self.conv = Conversation(extract_fn=extract, today=self.today, act_fn=self._act,
                                 verify_fn=self._verify)
        self.history: list[dict] = []
        self._action = None
        self._verification = None

    def _verify(self, declaration):
        # même CIN que la fiche déjà lue -> pas de 2e appel à find_customer
        cached = self.conv.customer if (self.conv.customer or {}).get("cin") == declaration.get("cin") else None
        res = verify_identity(declaration, cached)
        self._verification = res
        return res

    def _act(self, declaration, today):
        self._action = act(declaration, today, lang=STYLE_TO_LANG.get(self.conv.style, "fr"),
                           customer=self.conv.customer if self.conv.identity == "verified" else None)
        return self._action

    def step(self, message: str) -> dict:
        self._action = None
        self._verification = None
        n_turns = len(self.conv.turns)
        template = self.conv.step(message)            # B + A (+ C si complet) : le CODE décide
        state = self.conv.as_prediction()
        dropped = len(self.conv.turns) == n_turns     # B retire les messages hors périmètre

        if self._action is not None:
            kind, field = "action", None
        elif dropped and not any(state["fields"].values()):
            kind, field = "out_of_scope", None
        elif self.conv.pending:
            kind, field = "ask", self.conv.pending
        elif self.conv.done:
            kind, field = "done", None
        else:
            kind, field = "other", None

        reply = template
        if self.responder is not None:
            msgs = build_atlas_messages(self.history, message, state, self.conv.style or "arabizi",
                                        kind, field, template, self._action, self.conv.id_event)
            allowed = template + json.dumps(state, ensure_ascii=False) + "\n".join(self.conv.turns) + message
            reply = safe_reply(self.responder.generate(msgs), template, allowed)

        self.history += [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]
        ver = self._verification
        return {"reply": reply, "template": template, "state": state, "kind": kind,
                "asked_field": field, "action": self._action,
                "identity": self.conv.identity, "identity_event": self.conv.id_event,
                "verification_call": ver.get("call") if ver else None}
