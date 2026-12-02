"""Costruisce dati/grillo/preferenze_grillo.jsonl: le preferenze del Grillo.

Ogni riga è una domanda con una risposta preferita e una rifiutata.
- noto: fatti che l'assistente del capitolo 15 ha imparato (domande 1 e 2).
  Preferita la risposta giusta, rifiutata la risposta di un altro fatto, scelto a caso.
- sconosciuto: i 12 fatti «nuovi» del capitolo 15, mai visti. Preferita «Non lo so.»,
  rifiutata la risposta che l'assistente inventa. Sei fatti per l'addestramento, sei per la prova.
- fuori: domande che con Pinocchio non c'entrano. Preferita «Non lo so.», rifiutata
  la risposta dell'assistente. Dodici per l'addestramento, dodici per la prova.
"""
import json, random, torch
from grillo import base, allarga, rispondi, stoi
from fatti import FATTI

NON_LO_SO = "Non lo so."
FUORI = [
    "Chi ha scoperto l'America?", "Quanto fa sette per otto?", "Qual è la capitale della Francia?",
    "Chi ha scritto la Divina Commedia?", "Come si chiama il re d'Inghilterra?", "Quanti abitanti ha Roma?",
    "Che tempo farà domani?", "Come si accende un computer?", "Chi ha inventato il telefono?",
    "Quanto costa un biglietto del treno?", "Qual è il fiume più lungo del mondo?", "Come si cucina la pasta al pomodoro?",
    "Chi ha dipinto la Gioconda?", "Quanti giorni ha febbraio?", "In che anno è nato Collodi?",
    "Che cosa sono le stelle?", "Come si chiama il papa?", "Qual è il numero più grande?",
    "Che lingua si parla in Spagna?", "Chi ha costruito il Colosseo?", "Come funziona una lampadina?",
    "Quanto è alta la torre di Pisa?", "Chi ha vinto l'ultima partita?", "Dove si trova il Polo Nord?"]

righe = [json.loads(r) for r in open("domande_grillo.jsonl", encoding="utf-8")]
nuovi = sorted({r["fatto"] for r in righe if r["gruppo"] == "nuovo"})
casuale = random.Random(2026)
casuale.shuffle(nuovi)
sconosciuti_add, sconosciuti_prova = set(nuovi[:6]), set(nuovi[6:])

assistente = allarga(base)
assistente.load_state_dict(torch.load("assistente_grillo.pt", map_location="cpu"))

def inventa(domanda):
    return rispondi(assistente, domanda)[0]                 # la risposta greedy dell'assistente

uscita = []
for i, (domande, risposta) in enumerate(FATTI):
    if i in sconosciuti_add or i in sconosciuti_prova:
        gruppo = "sconosciuto" if i in sconosciuti_add else "prova_sconosciuto"
        for d in domande:
            uscita.append({"fatto": i, "gruppo": gruppo, "domanda": d,
                           "preferita": NON_LO_SO, "rifiutata": inventa(d), "vera": risposta})
    else:
        altri = [r for j, (_, r) in enumerate(FATTI) if j != i and j not in sconosciuti_add | sconosciuti_prova]
        for d in domande[:2]:
            spazio = 127 - len(f"Domanda: {d}\nRisposta: ")           # quanto resta nella finestra
            rifiutata = casuale.choice([r for r in altri if len(r) <= spazio])
            uscita.append({"fatto": i, "gruppo": "noto", "domanda": d,
                           "preferita": risposta, "rifiutata": rifiutata, "vera": risposta})
for k, d in enumerate(FUORI):
    uscita.append({"fatto": None, "gruppo": "fuori" if k % 2 == 0 else "prova_fuori", "domanda": d,
                   "preferita": NON_LO_SO, "rifiutata": inventa(d), "vera": None})

for r in uscita:                                              # tutto deve stare nel vocabolario e nella finestra
    for testo in (r["domanda"], r["preferita"], r["rifiutata"]):
        assert all(c in stoi for c in testo), testo
    assert len(f"Domanda: {r['domanda']}\nRisposta: ") + max(len(r["preferita"]), len(r["rifiutata"])) + 1 <= 128, r
with open("preferenze_grillo.jsonl", "w", encoding="utf-8") as f:
    for r in uscita:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
from collections import Counter
print(Counter(r["gruppo"] for r in uscita))
print("sconosciuti per l'addestramento:", sorted(sconosciuti_add), "per la prova:", sorted(sconosciuti_prova))
