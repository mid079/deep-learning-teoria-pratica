"""Costruisce dati/grillo/domande_grillo.jsonl da fatti.py, con una divisione fissa (seme 2026).
- 48 fatti «noti»: la prima e la seconda domanda vanno nell'addestramento, la terza è una riformulazione da verificare;
- 12 fatti «nuovi»: tutte e tre le domande restano fuori dall'addestramento;
- le domande libere vanno tutte nell'addestramento."""
import json, random
from fatti import FATTI, LIBERE

random.seed(2026)
indici = list(range(len(FATTI)))
random.shuffle(indici)
nuovi = set(indici[:12])
righe = []
for i, (domande, risposta) in enumerate(FATTI):
    for k, d in enumerate(domande):
        if i in nuovi:
            gruppo = "nuovo"
        else:
            gruppo = "addestramento" if k < 2 else "riformulata"
        righe.append({"fatto": i, "gruppo": gruppo, "domanda": d, "risposta": risposta})
for d, r in LIBERE:
    righe.append({"fatto": None, "gruppo": "addestramento", "domanda": d, "risposta": r})
with open("domande_grillo.jsonl", "w", encoding="utf-8") as f:
    for r in righe:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
from collections import Counter
print(Counter(r["gruppo"] for r in righe))
