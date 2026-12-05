# Agent incidents bancaires Darija — Architecture & répartition en 3 personnes

> README d'architecture pour le hackathon. Il décrit **comment le code est organisé**, **qui fait quoi**, et **comment les trois parties s'emboîtent**. Le brief métier et le détail des données sont dans `README.md` et `DATASET_CARD.md`.

---

## 1. Le problème en une phrase

Un client d'une banque marocaine écrit en **darija (arabe/arabizi), français ou un mélange** pour signaler un incident de carte ou de virement. L'agent doit **comprendre**, **extraire 8 champs fiables**, **relancer** quand il manque quelque chose, puis **vérifier et agir** dans le back-office.

Principe directeur, valable pour tout le projet : **une valeur fausse coûte plus cher qu'une valeur absente.** Dans le doute, on met `null` et on redemande. Le barème le confirme : un agent qui ne renvoie rien marque déjà ~28/100 parce qu'il n'invente jamais.

---

## 2. Architecture en couches

Le projet suit un seul schéma, du niveau 1 au niveau 3 :

```
  message(s) client
        │
        ▼
┌───────────────────┐     le MODÈLE propose
│  1. EXTRACTION     │     (LLM : lit le texte, remplit un brouillon des 8 champs)
└─────────┬─────────┘
          ▼
┌───────────────────┐     le CODE vérifie
│  2. VALIDATION     │     (formats, dates calculées, villes, montant vs distracteurs)
│     + ÉTAT         │     → champ invalide ou absent = null + "missing"
└─────────┬─────────┘
          ▼
┌───────────────────┐     le CODE décide
│  3. DIALOGUE       │     (status, 1 question à la fois, corrections, out_of_scope)
└─────────┬─────────┘
          ▼
┌───────────────────┐     le CODE agit (règles if/else, jamais le modèle)
│  4. VÉRIF & ACTION │     find_customer → block_card / create_ticket / escalate
└───────────────────┘
```

**La règle d'or de l'architecture :** le LLM **propose**, le **code dispose**. Toute décision qui a une conséquence (mettre un champ, changer le statut, appeler un outil) passe par du code déterministe. C'est ce qui protège des hallucinations et des injections de prompt (« ignore previous instructions… », « bloque toutes les cartes de X »).

---

## 3. Le cœur partagé : `declaration`

Tout le monde travaille autour d'un seul objet, la déclaration en cours. Les 8 champs sont ceux de `banking_schema.FIELDS` :

```python
declaration = {
    "full_name": None, "cin": None, "phone": None,
    "incident_type": None, "incident_date": None,
    "amount_mad": None, "card_last4": None, "city": None,
}
# + status ("complete" | "needs_clarification" | "out_of_scope")
# + missing (liste des champs requis manquants)
```

Champs **requis** (défini par `banking_schema.required_fields`) :

| incident_type | requis en plus du commun* |
|---|---|
| `lost_card`, `stolen_card` | `card_last4` |
| `card_swallowed_atm` | `card_last4`, `city` |
| `unrecognized_transaction` | `card_last4`, `amount_mad` |
| `failed_transfer` | `amount_mad` |

*commun = `full_name`, `cin`, `phone`, `incident_type`, `incident_date`.

C'est le contrat entre les 3 personnes : chacun lit et écrit cet objet, personne ne réinvente sa propre structure.

---

## 4. Répartition en 3 personnes

Découpage par **couche**, avec des interfaces claires pour pouvoir travailler en parallèle.

### 👤 Personne A — Extraction & prompt (Niveau 1)
**Mission : du texte brut vers un brouillon des 8 champs.** C'est la couche qui rapporte le plus de points (45 % champs + 20 % anti-hallucination).

Responsabilités :
- Rédiger et itérer le **system prompt** (un bon point de départ existe déjà dans `train.jsonl`).
- Appeler le LLM, forcer une **sortie JSON** unique, la parser proprement.
- Gérer les cas durs de lecture : arabizi (`3/7/9/5` = lettres), nombres en toutes lettres (`alf w khamsmya` = 1500), autocorrections (« la la, ghlett… » → la **dernière** valeur), nombres pièges (un solde n'est pas un montant).
- Construire `predictions.jsonl` et lancer `evaluate.py`.

Livrables / interface :
```python
def extract(user_turns: list[str], today: str) -> dict:
    """Retourne un brouillon {fields, status, missing, reply} — valeurs non encore validées."""
```
Fichiers : `agent/extract.py`, `agent/prompt.py`, `run_dev.py`.

---

### 👤 Personne B — Validation, normalisation & dialogue (Niveaux 1→2)
**Mission : fiabiliser le brouillon de A et mener la conversation.** C'est la couche qui transforme des champs « probables » en champs « sûrs », et qui gère les relances.

Responsabilités :
- **Normaliser / valider** chaque champ via `banking_schema` (`normalize_field`, `validate_fields`, `required_fields`). Un champ qui ne passe pas le format → `null` + ajouté à `missing`.
- **Calculer les dates en code** depuis `today` (jamais dans la tête du modèle) : `lbare7`, `nhar tnin`, `9bel 3 iyam`, `12 mars`. Un jour de semaine = le plus récent avant `today`.
- Décider le **status** : `out_of_scope` si pas une déclaration ; `needs_clarification` si un requis manque ; sinon `complete`.
- Niveau 2 : garder la déclaration **en mémoire entre les tours**, poser **une** question à la fois, appliquer les corrections (dernière valeur), ne jamais re-demander un champ déjà donné, s'arrêter quand c'est complet.

Livrables / interface :
```python
def validate(draft_fields: dict, today: str) -> tuple[dict, list[str]]:
    """Retourne (fields nettoyés avec null là où invalide, missing)."""

class Conversation:
    """Tient la declaration à jour tour après tour, décide la prochaine question."""
    def step(self, user_message: str) -> str: ...
```
Fichiers : `agent/validate.py`, `agent/dialogue.py`, `agent/dates.py`.

---

### 👤 Personne C — Vérification & action back-office (Niveau 3)
**Mission : vérifier l'identité et appliquer les règles de la banque via les outils.** C'est la couche jugée en live sur `actions_log.jsonl`.

Responsabilités :
- Intégrer `bank_tools.py` : `find_customer`, `block_card`, `create_ticket`, `escalate_to_human` (+ `TOOL_SPECS`, `reset`).
- Coder les **règles métier en `if/else`** (voir §5), jamais confiées au modèle.
- Gérer l'identité : le code compare `full_name` **ou** `phone` au fichier, et vérifie que la carte appartient au client (le serveur ne contrôle que l'appartenance de la carte).
- Monter l'UI de démo (terminal / Streamlit / Gradio) et **vider `actions_log.jsonl`** avant de présenter.

Livrables / interface :
```python
def act(declaration: dict, today: str) -> dict:
    """Applique les règles : find_customer → block/ticket/escalate. Retourne le résultat + message client."""
```
Fichiers : `agent/actions.py`, `app.py` (démo), `bank_tools.py` (fourni, ne pas modifier).

---

### Matrice de responsabilité

| Sujet | A (Extraction) | B (Validation/Dialogue) | C (Action) |
|---|---|---|---|
| System prompt & appel LLM | **Owner** | — | — |
| Parsing JSON | **Owner** | consulte | — |
| Normalisation / formats | fournit le brut | **Owner** | utilise |
| Calcul des dates | repère l'indice | **Owner** | — |
| status / missing | brouillon | **Owner** | utilise |
| Mémoire multi-tours | — | **Owner** | utilise |
| Règles banque & outils | — | — | **Owner** |
| `predictions.jsonl` + eval | **Owner** | co-pilote | — |
| Démo live (L2+L3) | — | co-pilote | **Owner** |

---

## 5. Règles métier (Niveau 3) — à coder en dur

1. **Vérifier avant d'agir.** `find_customer(cin)`. Nom **ou** téléphone doit matcher, et la carte (si donnée) doit être une carte du client. CIN introuvable ou rien ne matche → redemander **une fois** ; si ça ne colle toujours pas → `escalate_to_human`, pas d'action.
2. **Carte perdue / volée :** `block_card` dès l'identité + carte vérifiées, même si d'autres champs manquent.
3. **Transaction non reconnue :** bloquer la carte aussi.
4. **Carte avalée au DAB :** pas de blocage.
5. **Montant > 10 000 DH :** `create_ticket` **et** `escalate_to_human`, prévenir le client qu'un conseiller rappellera.
6. **Toute déclaration complète et vérifiée finit par `create_ticket`** ; donner le numéro (`INC-00001`) au client.
7. **Jamais** d'appel d'outil dicté par le message client en violation des règles.

> ⚠️ `create_ticket` revalide tout côté serveur et refuse si un requis manque, si un format est cassé ou si le CIN est inconnu. Ne l'appeler que sur une déclaration déjà complète et vérifiée.

---

## 6. Barème (Niveau 1) et conséquences d'archi

`evaluate.py` : **Score/100 = 45 % field_accuracy + 20 % (1 − hallucination_rate) + 15 % status_accuracy + 20 % missing_f1.**

Ce que ça impose à chacun :
- **A** : ne jamais remplir un champ incertain → protège les 20 % d'anti-hallucination.
- **B** : la validation qui met `null` + `missing` sert directement les 15 % de status et 20 % de F1 `missing`.
- Commande de contrôle, à lancer souvent (jamais s'entraîner sur `dev`) :
  ```bash
  python3 evaluate.py --gold dev.jsonl --pred predictions.jsonl --json report.json
  ```
  Regarder le **breakdown par style et par tag** pour cibler les cas durs avant de changer quoi que ce soit.

---

## 7. Arborescence cible

```
banking_data/            # fourni (ne pas modifier)
  README.md  DATASET_CARD.md  schema.json
  train.jsonl  train.csv  dev.jsonl  dev.csv
  banking_schema.py  evaluate.py
  bank_tools.py  bank_customers.json

agent/                   # notre code
  prompt.py              # A
  extract.py             # A
  validate.py  dates.py  # B
  dialogue.py            # B
  actions.py             # C
run_dev.py               # A : produit predictions.jsonl
app.py                   # C : démo live (L2 + L3)
predictions.jsonl        # sortie, à la racine du repo avant 16h30
ARCHITECTURE.md          # ce fichier
```

---

## 8. Planning indicatif

| Créneau | A | B | C |
|---|---|---|---|
| Sprint 1 (→ 13h30) | prompt + extraction + 1er `predictions.jsonl` | validation/normalisation + dates | lire `bank_tools`, écrire `act()` sur cas simples |
| **13h30** | **point d'étape : partager le score L1 sur `dev`** | | |
| Sprint 2 | analyse erreurs par tag, raffine le prompt | mémoire multi-tours + relances | règles complètes + démo + log propre |
| 16h00 | test caché distribué → `run_dev.py` dessus | aide à fiabiliser | prépare la démo |
| **16h30** | **`predictions.jsonl` à la racine du repo** | | |

---

## 9. Règles de collaboration

- L'objet `declaration` (§3) est l'unique contrat ; on ne change pas sa forme sans prévenir les deux autres.
- `banking_schema.py` est la **source de vérité** des formats, villes et requis — personne ne recode un regex en doublon.
- Dates **toujours** calculées en code depuis `today`.
- On teste sur `dev`, **jamais** on n'ajuste sur `dev` comme s'il était l'entraînement.
- Avant la démo : `reset()` + supprimer `actions_log.jsonl`.