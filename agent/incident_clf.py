"""incident_type par DarijaBERT fine-tuné + PROTOTYPES (comparaison de vecteurs).

Idée
  1. Fine-tuning : DarijaBERT apprend à séparer les classes sur train.jsonl
       5 types d'incident + "unknown" (pas encore dit) + "out_of_scope"
  2. Prototypes : on encode tous les exemples d'entraînement avec le modèle fine-tuné ;
     le vecteur moyen de chaque classe = son PROTOTYPE (7 vecteurs, normalisés).
  3. Prédiction : on encode ce que le client a écrit (tous ses messages) et on prend
     le prototype le plus proche (similarité cosinus). Trop loin de tout -> None
     (l'agent demandera « chno w9a3 ? » au lieu d'inventer).

Entraîner (sur la VM, depuis la racine du repo — JAMAIS sur dev) :
    python3 -m agent.incident_clf train --train banking_data/train.jsonl --out models/incident_clf
Évaluer (dev sert seulement à MESURER) :
    python3 -m agent.incident_clf eval --data banking_data/dev.jsonl
Essayer :
    python3 -m agent.incident_clf predict "salam mchat liya la carte"

L'agent l'utilise automatiquement si models/incident_clf/prototypes.pt existe
(voir agent/extract.py, INCIDENT_MODE=hybrid|bert|regex).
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
DEFAULT_MODEL = "SI2M-Lab/DarijaBERT"     # essayer aussi SI2M-Lab/DarijaBERT-mix (arabizi)
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "models" / "incident_clf"


# --------------------------------------------------------------------------- #
# Données : une conversation -> un exemple par réponse assistant              #
# --------------------------------------------------------------------------- #
def _label(answer: dict) -> str:
    if answer.get("status") == "out_of_scope":
        return "out_of_scope"
    t = (answer.get("fields") or answer).get("incident_type")
    return t if t in TYPES else "unknown"


def load_samples(path) -> list[tuple[str, str]]:
    """[(messages client concaténés, label)] depuis train.jsonl (chat) ou dev.jsonl (user_turns+gold)."""
    samples = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ex = json.loads(line)
        if ex.get("user_turns") and ex.get("gold"):
            samples.append((SEP.join(ex["user_turns"]), _label(ex["gold"])))
            continue
        turns, labelled = [], False
        for m in ex.get("messages", []):
            if m.get("role") == "user":
                turns.append(m["content"])
            elif m.get("role") == "assistant" and turns:
                try:
                    answer = json.loads(m["content"])
                except (json.JSONDecodeError, TypeError):
                    continue
                samples.append((SEP.join(turns), _label(answer)))
                labelled = True
        gold = ex.get("expected") or ex.get("gold")
        if turns and gold and not labelled:
            samples.append((SEP.join(turns), _label(gold)))
    return samples


# --------------------------------------------------------------------------- #
# Encodeur : texte -> vecteur normalisé                                        #
# --------------------------------------------------------------------------- #
def _embed(encoder, tok, texts, device, max_len=160, batch_size=32):
    import torch
    vecs = []
    encoder.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt").to(device)
            out = encoder(**enc)
            v = getattr(out, "pooler_output", None)
            if v is None:                                   # pas de pooler : moyenne des tokens
                mask = enc["attention_mask"].unsqueeze(-1).float()
                v = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
            vecs.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu())
    return torch.cat(vecs) if vecs else torch.empty(0)


def build_prototypes(encoder, tok, samples, device, max_len=160):
    """Vecteur moyen (normalisé) de chaque classe présente dans samples."""
    import torch
    vecs = _embed(encoder, tok, [t for t, _ in samples], device, max_len)
    labels = [l for _, l in samples]
    protos, names = [], []
    for lab in LABELS:
        idx = [i for i, l in enumerate(labels) if l == lab]
        if idx:
            protos.append(torch.nn.functional.normalize(vecs[idx].mean(0), dim=-1))
            names.append(lab)
    return torch.stack(protos), names


# --------------------------------------------------------------------------- #
# Entraînement                                                                 #
# --------------------------------------------------------------------------- #
def train(train_path, out_dir=DEFAULT_DIR, model_name=DEFAULT_MODEL, epochs=3, batch_size=16,
          lr=3e-5, max_len=160, val_split=0.1, seed=13):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lab2id = {l: i for i, l in enumerate(LABELS)}

    data = load_samples(train_path)
    random.shuffle(data)
    n_val = int(len(data) * val_split) if len(data) >= 20 else 0
    val, tr = data[:n_val], data[n_val:]          # validation = morceau de TRAIN (pas dev)
    print(f"train={len(tr)} val={len(val)} device={device}")
    print("classes :", dict(Counter(l for _, l in tr)))

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.truncation_side = "left"                  # garder les DERNIERS messages (corrections)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=lab2id).to(device)

    def collate(batch):
        enc = tok([t for t, _ in batch], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt")
        enc["labels"] = torch.tensor([lab2id[l] for _, l in batch])
        return enc

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loader = DataLoader(tr, batch_size=batch_size, shuffle=True, collate_fn=collate)
    total = max(1, epochs * len(loader))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, total // 10)) * max(0.0, (total - s) / total))

    best, out_dir = -1.0, Path(out_dir)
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
        # prototypes calculés sur train, mesurés sur la validation
        protos, names = build_prototypes(model.base_model, tok, tr, device, max_len)
        acc = _accuracy(model.base_model, tok, protos, names, val, device, max_len) if val else float("nan")
        print(f"epoch {ep}: accuracy prototypes (val) = {acc:.3f}")
        if not val or acc >= best:
            best = acc
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            torch.save({"prototypes": protos, "labels": names}, out_dir / "prototypes.pt")
            print(f"  -> sauvegardé dans {out_dir}")
    return best


def _accuracy(encoder, tok, protos, names, samples, device, max_len):
    vecs = _embed(encoder, tok, [t for t, _ in samples], device, max_len)
    pred = (vecs @ protos.T).argmax(-1).tolist()
    return sum(names[p] == l for p, (_, l) in zip(pred, samples)) / max(1, len(samples))


# --------------------------------------------------------------------------- #
# Prédiction (utilisée par l'extraction, à chaque tour)                        #
# --------------------------------------------------------------------------- #
class IncidentClassifier:
    """clf.predict(["salam", "mchat liya la carte"])
       -> {"incident_type": "lost_card", "label": "lost_card", "similarity": 0.93,
           "scores": {"lost_card": 0.93, "stolen_card": 0.41, ...}}"""

    def __init__(self, model_dir=DEFAULT_DIR, threshold: float = 0.6, margin: float = 0.05,
                 max_len: int = 160, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()          # pas de « LOAD REPORT » dans la démo
        hf_logging.disable_progress_bar()
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.tok.truncation_side = "left"
        self.encoder = AutoModel.from_pretrained(model_dir).to(self.device).eval()
        saved = torch.load(Path(model_dir) / "prototypes.pt", map_location="cpu")
        self.protos, self.labels = saved["prototypes"], saved["labels"]
        self.threshold, self.margin, self.max_len = threshold, margin, max_len
        self._cache: dict[str, dict] = {}

    def predict(self, user_turns) -> dict:
        text = user_turns if isinstance(user_turns, str) else SEP.join(user_turns)
        if text in self._cache:
            return self._cache[text]
        v = _embed(self.encoder, self.tok, [text], self.device, self.max_len)[0]
        sims = (self.protos @ v).tolist()
        order = sorted(range(len(sims)), key=lambda i: -sims[i])
        best = order[0]
        second = sims[order[1]] if len(order) > 1 else -1.0
        label, sim = self.labels[best], sims[best]
        sure = sim >= self.threshold and (sim - second) >= self.margin
        out = {"incident_type": label if (label in TYPES and sure) else None,
               "label": label, "similarity": round(sim, 3),
               "scores": {l: round(s, 3) for l, s in zip(self.labels, sims)}}
        self._cache[text] = out
        return out


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", required=True)
    t.add_argument("--out", default=str(DEFAULT_DIR))
    t.add_argument("--model", default=DEFAULT_MODEL)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--lr", type=float, default=3e-5)
    e = sub.add_parser("eval")
    e.add_argument("--data", required=True)
    e.add_argument("--model-dir", default=str(DEFAULT_DIR))
    p = sub.add_parser("predict")
    p.add_argument("--model-dir", default=str(DEFAULT_DIR))
    p.add_argument("turns", nargs="+", help="messages client, dans l'ordre")
    s = sub.add_parser("stats")
    s.add_argument("path")
    a = ap.parse_args()

    if a.cmd == "train":
        train(a.train, a.out, a.model, a.epochs, a.batch_size, a.lr)
    elif a.cmd == "eval":
        clf = IncidentClassifier(a.model_dir)
        smp = load_samples(a.data)
        ok = sum(clf.predict(t)["label"] == l for t, l in smp)
        types = [(t, l) for t, l in smp if l in TYPES]
        ok_t = sum(clf.predict(t)["incident_type"] == l for t, l in types)
        print(f"{len(smp)} exemples : accuracy 7 classes = {ok / max(1, len(smp)):.3f} ; "
              f"incident_type correct (seuil compris) = {ok_t / max(1, len(types)):.3f}")
    elif a.cmd == "predict":
        print(json.dumps(IncidentClassifier(a.model_dir).predict(a.turns), ensure_ascii=False, indent=1))
    else:
        smp = load_samples(a.path)
        print(len(smp), "exemples", dict(Counter(l for _, l in smp)))
