"""Gli strumenti del capitolo 15 per l'assistente del Grillo.

Dal capitolo 16 in poi li importiamo da qui invece di ricopiarli:

    from grillo import base, gruppi, allarga, lotto, perdita_risposte, rispondi, pagella

Il modulo legge dalla cartella corrente vocabolario_collodi.json,
minigpt_collodi_pinocchio.pt e domande_grillo.jsonl.
"""
import json
import torch
import torch.nn.functional as F
from minigpt import MiniGPT, T

device = "cuda" if torch.cuda.is_available() else "cpu"
caratteri = json.load(open("vocabolario_collodi.json", encoding="utf-8"))
stoi = {c: i for i, c in enumerate(caratteri)}
itos = {i: c for i, c in enumerate(caratteri)}
FINE = len(caratteri)                                  # il token di fine: il numero 77
itos[FINE] = "⟨fine⟩"

base = MiniGPT(len(caratteri), 192, 6, 6)              # il modello dell'Officina C, dopo Pinocchio
base.load_state_dict(torch.load("minigpt_collodi_pinocchio.pt", map_location="cpu"))

righe = [json.loads(r) for r in open("domande_grillo.jsonl", encoding="utf-8")]
gruppi = {g: [r for r in righe if r["gruppo"] == g] for g in ["addestramento", "riformulata", "nuovo"]}


def allarga(vecchio, nuovi=1):
    """Un modello identico, con `nuovi` token in più nel vocabolario."""
    V, D = vecchio.embedding.weight.shape
    teste, strati = vecchio.blocchi[0].attenzione.teste, len(vecchio.blocchi)
    nuovo = MiniGPT(V + nuovi, D, teste, strati)
    stato = vecchio.state_dict()
    with torch.no_grad():
        for nome, p in nuovo.state_dict().items():
            if nome in ("embedding.weight", "uscita.weight", "uscita.bias"):
                p[:V] = stato[nome]                    # le righe vecchie si copiano, la nuova resta casuale
            else:
                p.copy_(stato[nome])
    return nuovo


def esempio(r, maschera=True):
    """Una coppia domanda-risposta diventa ingresso e bersagli."""
    domanda = [stoi[c] for c in f"Domanda: {r['domanda']}\nRisposta: "]
    risposta = [stoi[c] for c in r["risposta"]] + [FINE]
    seq = domanda + risposta
    x, y = seq[:-1], seq[1:]
    if maschera:
        y = [-100] * (len(domanda) - 1) + y[len(domanda) - 1:]
    return x, y


def lotto(rr, maschera=True):
    """Più esempi in un tensore solo, allungati con il token di fine."""
    coppie = [esempio(r, maschera) for r in rr]
    L = max(len(x) for x, _ in coppie)
    X = torch.full((len(coppie), L), FINE)
    Y = torch.full((len(coppie), L), -100)
    for i, (x, y) in enumerate(coppie):
        X[i, :len(x)] = torch.tensor(x)
        Y[i, :len(y)] = torch.tensor(y)
    return X.to(device), Y.to(device)


def perdita_risposte(modello, rr):
    """La perdita media sui soli caratteri delle risposte (fine compresa)."""
    X, Y = lotto(rr)
    modello.eval()
    with torch.no_grad():
        L = F.cross_entropy(modello(X).reshape(-1, FINE + 1), Y.reshape(-1)).item()
    modello.train()
    return L


def rispondi(modello, domanda, massimo=120):
    """Risposta greedy: si ferma al token di fine, o dopo `massimo` caratteri."""
    contesto = [stoi[c] for c in f"Domanda: {domanda}\nRisposta: "]
    inizio = len(contesto)
    modello.eval()
    with torch.no_grad():
        for _ in range(massimo):
            prossimo = modello(torch.tensor([contesto[-T:]], device=device))[0, -1].argmax().item()
            if prossimo == FINE:
                return "".join(itos[i] for i in contesto[inizio:]), True
            contesto.append(prossimo)
    return "".join(itos[i] for i in contesto[inizio:]), False


risposte_viste = {r["risposta"] for r in gruppi["addestramento"]}


def pagella(modello, rr):
    """Giuste, di un altro fatto, inventate; e quante volte si ferma da solo."""
    conta = {"giusta": 0, "di un altro fatto": 0, "inventata": 0, "fermata": 0}
    for r in rr:
        testo, fermato = rispondi(modello, r["domanda"])
        if testo == r["risposta"]:
            conta["giusta"] += 1
        elif testo in risposte_viste:
            conta["di un altro fatto"] += 1
        else:
            conta["inventata"] += 1
        conta["fermata"] += fermato
    return {k: round(v / len(rr), 2) for k, v in conta.items()}
