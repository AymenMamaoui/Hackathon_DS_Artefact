"""Classifieur incident_type : DarijaBERT fine-tuné, pensé pour la CONVERSATION.

Idée : à chaque tour, on donne au modèle TOUS les messages client reçus jusque-là,
et il prédit l'une de ces 7 classes :
    5 types d'incident | "unknown" (pas encore dit -> l'agent doit demander) | "out_of_scope"
Les exemples sont construits tour par tour à partir de train.jsonl : le tour 1 d'une
conversation où le client n'a pas encore dit ce qui s'est passé est étiqueté "unknown".

Entraîner (sur la VM, depuis la racine du repo) :
    python3 -m agent.incident_clf train --train banking_data/train.jsonl \
        --dev banking_data/dev.jsonl --out models/incident_clf
Prédire :
    from agent.incident_clf import IncidentClassifier
    clf = IncidentClassifier("models/incident_clf")
    clf.predict(["salam", "tlfat lia la carte lbare7"])
    # -> {"incident_type": "lost_card", "label": "lost_card", "confidence": 0.97}
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

TYPES = ["lost_card", "stolen_card", "card_swallowed_atm",
         "unrecognized_transaction", "failed_transfer"]
LABELS = TYPES + ["unknown", "out_of_scope"]
SEP = " | "
DEFAULT_MODEL = "SI2M-Lab/DarijaBERT"   # essayer aussi DarijaBERT-arabizi / DarijaBERT-mix


# --------------------------------------------------------------------------- #
# Données : une conversation -> un exemple PAR TOUR                            #
# --------------------------------------------------------------------------- #
def _label(answer: dict) -> str:
    if answer.get("status") == "out_of_scope":
        return "out_of_scope"
    t = (answer.get("fields") or answer).get("incident_type")
    return t if t in TYPES else "unknown"


def load_samples(path: str | Path) -> list[tuple[str, str]]:
    """[(texte des tours client concaténés, label), ...]"""
    samples = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ex = json.loads(line)
        turns = []
        if ex.get("user_turns") and ex.get("gold"):          # format dev.jsonl
            samples.append((SEP.join(ex["user_turns"]), _label(ex["gold"])))
            continue
        for m in ex.get("messages", []):
            if m.get("role") == "user":
                turns.append(m["content"])
            elif m.get("role") == "assistant" and turns:
                try:
                    answer = json.loads(m["content"])
                except (json.JSONDecodeError, TypeError):
                    continue
                samples.append((SEP.join(turns), _label(answer)))
        # format "gold" sans réponse assistant : étiquette au niveau de l'exemple
        gold = ex.get("expected") or ex.get("gold") or (ex if "fields" in ex else None)
        if turns and gold and not any(m.get("role") == "assistant" for m in ex.get("messages", [])):
            samples.append((SEP.join(turns), _label(gold)))
    return samples


# --------------------------------------------------------------------------- #
# Entraînement                                                                 #
# --------------------------------------------------------------------------- #
def train(train_path, dev_path, out_dir, model_name=DEFAULT_MODEL,
          epochs=3, batch_size=16, lr=3e-5, max_len=160, seed=13):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lab2id = {l: i for i, l in enumerate(LABELS)}

    tr = load_samples(train_path)
    dv = load_samples(dev_path) if dev_path else []
    print(f"train={len(tr)} dev={len(dv)} device={device}")
    print("labels train:", dict(Counter(l for _, l in tr)))

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.truncation_side = "left"      # garder les DERNIERS tours (corrections du client)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=lab2id).to(device)

    def collate(batch):
        enc = tok([t for t, _ in batch], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt")
        enc["labels"] = torch.tensor([lab2id[l] for _, l in batch])
        return enc

    @torch.no_grad()
    def evaluate(data):
        model.eval()
        ok = 0
        for b in DataLoader(data, batch_size=64, collate_fn=collate):
            b = {k: v.to(device) for k, v in b.items()}
            ok += (model(**b).logits.argmax(-1) == b["labels"]).sum().item()
        return ok / max(len(data), 1)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loader = DataLoader(tr, batch_size=batch_size, shuffle=True, collate_fn=collate)
    total = epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / max(1, total // 10)) * max(0.0, (total - s) / total))

    best = -1.0
    for ep in range(1, epochs + 1):
        model.train()
        for i, b in enumerate(loader, 1):
            b = {k: v.to(device) for k, v in b.items()}
            loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            if i % 50 == 0:
                print(f"  epoch {ep} step {i}/{len(loader)} loss={loss.item():.3f}")
        acc = evaluate(dv) if dv else float("nan")
        print(f"epoch {ep}: dev accuracy = {acc:.3f}")
        if not dv or acc > best:
            best = acc
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            print(f"  -> sauvegardé dans {out_dir}")
    return best


# --------------------------------------------------------------------------- #
# Prédiction (utilisée par l'extraction, à chaque tour)                        #
# --------------------------------------------------------------------------- #
class IncidentClassifier:
    def __init__(self, model_dir: str, threshold: float = 0.6, max_len: int = 160):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.tok.truncation_side = "left"
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.labels = [self.model.config.id2label[i] for i in range(len(self.model.config.id2label))]
        self.threshold, self.max_len = threshold, max_len

    def predict(self, user_turns: list[str]) -> dict:
        enc = self.tok(SEP.join(user_turns), truncation=True,
                       max_length=self.max_len, return_tensors="pt")
        with self.torch.no_grad():
            probs = self.model(**enc).logits.softmax(-1)[0]
        conf, idx = probs.max(0)
        label, conf = self.labels[idx.item()], conf.item()
        # Pas sûr => null : mieux vaut redemander qu'inventer
        incident = label if label in TYPES and conf >= self.threshold else None
        return {"incident_type": incident, "label": label, "confidence": round(conf, 3)}


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", required=True)
    t.add_argument("--dev")
    t.add_argument("--out", default="models/incident_clf")
    t.add_argument("--model", default=DEFAULT_MODEL)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--lr", type=float, default=3e-5)
    p = sub.add_parser("predict")
    p.add_argument("--model-dir", default="models/incident_clf")
    p.add_argument("turns", nargs="+", help="messages client, dans l'ordre")
    s = sub.add_parser("stats")
    s.add_argument("path")
    a = ap.parse_args()

    if a.cmd == "train":
        train(a.train, a.dev, a.out, a.model, a.epochs, a.batch_size, a.lr)
    elif a.cmd == "predict":
        print(IncidentClassifier(a.model_dir).predict(a.turns))
    else:
        smp = load_samples(a.path)
        print(len(smp), "exemples", dict(Counter(l for _, l in smp)))
        for txt, lab in smp[:5]:
            print(f"  [{lab}] {txt[:100]}")
