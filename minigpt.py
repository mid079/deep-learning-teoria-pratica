"""Il mini-GPT costruito nel capitolo 13, con la preparazione dei dati di Pinocchio.

Dal capitolo 14 in poi lo importiamo da qui invece di ricopiarlo:

    from minigpt import dati_pinocchio, MiniGPT
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

T = 128   # lunghezza delle finestre: la memoria massima del modello


def dati_pinocchio(percorso="pinocchio.txt", T=T):
    """Legge il testo e prepara tutto quello che serve, come nel capitolo 13."""
    testo = open(percorso, encoding="utf-8").read()
    caratteri = sorted(set(testo))
    stoi = {c: i for i, c in enumerate(caratteri)}      # carattere -> indice
    itos = {i: c for i, c in enumerate(caratteri)}      # indice -> carattere
    dati = torch.tensor([stoi[c] for c in testo])
    n = int(0.9 * len(dati))                            # 90% training, 10% validazione
    train, val = dati[:n], dati[n:]
    nv = (len(val) - 1) // T                            # finestre di validazione intere
    Xva = val[: nv * T].view(nv, T)
    Yva = val[1 : nv * T + 1].view(nv, T)               # gli stessi caratteri, spostati di uno
    return testo, stoi, itos, train, val, Xva, Yva


def finestre(sorgente, B=32, T=T):
    """B finestre casuali di T caratteri, con i bersagli spostati di una posizione."""
    ix = torch.randint(0, len(sorgente) - T - 1, (B,))
    X = torch.stack([sorgente[i : i + T] for i in ix])
    Y = torch.stack([sorgente[i + 1 : i + T + 1] for i in ix])
    return X, Y


class MoltiSguardi(nn.Module):
    def __init__(self, D, teste, dropout, T=T):
        super().__init__()
        self.teste = teste
        self.qkv = nn.Linear(D, 3 * D, bias=False)           # query, key e value di tutte le teste
        self.proiezione = nn.Linear(D, D)                    # mescola le uscite delle teste
        self.drop = nn.Dropout(dropout)
        self.register_buffer("maschera", torch.tril(torch.ones(T, T)))

    def forward(self, x):
        B, t, D = x.shape
        Q, K, V = self.qkv(x).split(D, dim=2)                # tre tensori (B, t, D)
        # ogni vettore da D numeri diventa 'teste' pezzi da D / teste
        Q, K, V = [z.view(B, t, self.teste, D // self.teste).transpose(1, 2) for z in (Q, K, V)]
        A = Q @ K.transpose(-2, -1) / (D // self.teste) ** 0.5   # (B, teste, t, t)
        A = A.masked_fill(self.maschera[:t, :t] == 0, float("-inf"))
        A = self.drop(F.softmax(A, dim=-1))
        y = (A @ V).transpose(1, 2).reshape(B, t, D)         # le teste rimesse in fila
        return self.drop(self.proiezione(y))


class Blocco(nn.Module):
    def __init__(self, D, teste, dropout, T=T):
        super().__init__()
        self.norma1 = nn.LayerNorm(D)
        self.attenzione = MoltiSguardi(D, teste, dropout, T)
        self.norma2 = nn.LayerNorm(D)
        self.pensiero = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(),
                                      nn.Linear(4 * D, D), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attenzione(self.norma1(x))   # guardare, e aggiungere al quaderno
        x = x + self.pensiero(self.norma2(x))     # pensare, e aggiungere al quaderno
        return x


class MiniGPT(nn.Module):
    def __init__(self, V, D=128, teste=4, strati=4, dropout=0.2, T=T):
        super().__init__()
        self.embedding = nn.Embedding(V, D)
        self.posizione = nn.Embedding(T, D)
        self.drop = nn.Dropout(dropout)
        self.blocchi = nn.Sequential(*[Blocco(D, teste, dropout, T) for _ in range(strati)])
        self.norma = nn.LayerNorm(D)                         # un'ultima normalizzazione
        self.uscita = nn.Linear(D, V)

    def forward(self, X):
        x = self.drop(self.embedding(X) + self.posizione(torch.arange(X.shape[1], device=X.device)))
        x = self.blocchi(x)
        return self.uscita(self.norma(x))
