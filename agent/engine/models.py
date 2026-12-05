"""Modeles appris sur train (CPU, < 2 minutes) :
- IncidentClassifier : TF-IDF caracteres + mots -> 5 types + out_of_scope
- NameTagger        : CRF qui repere le nom complet dans le texte (n'importe quelle ecriture)
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

from agent.engine.data import gold_fields
from agent.engine.normalize import basic_clean

MODEL_PATH = Path(__file__).resolve().parents[2] / "models.pkl"  # racine du depot
OOS = "out_of_scope"


def incident_label(gold: dict) -> str | None:
    if not gold:
        return None
    if gold.get("status") == OOS:
        return OOS
    return gold_fields(gold).get("incident_type")


class IncidentClassifier:
    def __init__(self):
        self.pipe = make_pipeline(
            FeatureUnion([
                ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                                      max_features=200_000)),
                ("w", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"[\w']+")),
            ]),
            LogisticRegression(max_iter=3000, C=8, class_weight="balanced"),
        )

    def fit(self, texts, labels):
        self.pipe.fit([basic_clean(t).lower() for t in texts], labels)
        return self

    def predict_proba(self, text: str) -> dict:
        p = self.pipe.predict_proba([basic_clean(text).lower()])[0]
        return dict(zip(self.pipe.classes_, p))

    def predict(self, text: str) -> tuple[str, float]:
        p = self.predict_proba(text)
        lab = max(p, key=p.get)
        return lab, p[lab]


# ------------------------------------------------------------------ CRF noms
TOK_RE = re.compile(r"[\w؀-ۿ'’-]+|[^\w\s]", re.UNICODE)


def tokenize(text: str):
    return [(m.group(0), m.start(), m.end()) for m in TOK_RE.finditer(text)]


def _shape(w: str) -> str:
    if re.search(r"[؀-ۿ]", w):
        return "AR"
    if w.isdigit():
        return "D"
    if re.search(r"\d", w):
        return "AD"  # arabizi avec chiffres
    if w[:1].isupper():
        return "Cap" if not w.isupper() else "UP"
    return "low"


def _feats(toks, i):
    w = toks[i][0]
    f = {"b": 1.0, "w": w.lower(), "shape": _shape(w), "p3": w[:3].lower(), "s3": w[-3:].lower(),
         "len": min(len(w), 12), "has_digit": any(c.isdigit() for c in w)}
    for d in (-3, -2, -1, 1, 2):
        j = i + d
        if 0 <= j < len(toks):
            f[f"{d}w"] = toks[j][0].lower()
            f[f"{d}shape"] = _shape(toks[j][0])
        else:
            f[f"{d}w"] = "<pad>"
    f["-2-1"] = f.get("-2w", "") + "|" + f.get("-1w", "")
    return f


def _bio(text: str, name: str | None):
    toks = tokenize(text)
    labels = ["O"] * len(toks)
    if name:
        start = text.rfind(name)
        if start >= 0:
            end = start + len(name)
            first = True
            for k, (_, s, e) in enumerate(toks):
                if s >= start and e <= end:
                    labels[k] = "B" if first else "I"
                    first = False
    return toks, labels


class NameTagger:
    def __init__(self):
        import sklearn_crfsuite

        self.crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.05, c2=0.05, max_iterations=150,
                                        all_possible_transitions=True)

    def fit(self, texts, names):
        X, Y = [], []
        for t, n in zip(texts, names):
            t = basic_clean(t)
            toks, labs = _bio(t, n)
            if n and "B" not in labs:
                continue  # nom introuvable tel quel : on ne l'apprend pas
            X.append([_feats(toks, i) for i in range(len(toks))])
            Y.append(labs)
        self.crf.fit(X, Y)
        return self

    def predict(self, text: str, min_conf: float = 0.5) -> str | None:
        t = basic_clean(text)
        toks = tokenize(t)
        if not toks:
            return None
        X = [_feats(toks, i) for i in range(len(toks))]
        labs = self.crf.predict_single(X)
        marg = self.crf.predict_marginals_single(X)
        spans, cur = [], None
        for i, lab in enumerate(labs):
            if lab == "B" or (lab == "I" and cur is None):
                if cur:
                    spans.append(cur)
                cur = [i, i]
            elif lab == "I":
                cur[1] = i
            else:
                if cur:
                    spans.append(cur)
                cur = None
        if cur:
            spans.append(cur)
        best = None
        for s, e in spans:  # la derniere mention gagne (corrections)
            conf = float(np.mean([1 - marg[k]["O"] for k in range(s, e + 1)]))
            if conf >= min_conf:
                best = t[toks[s][1]:toks[e][2]]
        return best


def train_models(train_rows, save: bool = True):
    texts = [r["text"] for r in train_rows]
    labels = [incident_label(r["gold"]) for r in train_rows]
    keep = [i for i, l in enumerate(labels) if l]
    clf = IncidentClassifier().fit([texts[i] for i in keep], [labels[i] for i in keep])
    names = [gold_fields(r["gold"]).get("full_name") for r in train_rows]
    tagger = NameTagger().fit(texts, names)
    # types pour lesquels un montant apparait vraiment dans train (sinon : montant = distracteur)
    from collections import Counter
    tot, with_amt = Counter(), Counter()
    for r in train_rows:
        g = gold_fields(r["gold"])
        if g.get("incident_type"):
            tot[g["incident_type"]] += 1
            with_amt[g["incident_type"]] += g.get("amount_mad") is not None
    amount_types = {t for t in tot if with_amt[t] / tot[t] >= 0.05}
    print("types avec montant dans train :", {t: round(with_amt[t] / tot[t], 2) for t in tot})
    models = {"clf": clf, "names": tagger, "amount_types": amount_types}
    if save:
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(models, f)
    return models


def load_models():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)
