"""Gli strumenti per le immagini del capitolo 19, riusati nei capitoli successivi.

    from immagini import carica_mnist                 # capitolo 20
    from immagini import MiniClip, codifica, prepara   # capitolo 21: il mini-CLIP
"""
import io
import numpy as np
import pandas as pd
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from huggingface_hub import hf_hub_download


def carica_mnist(parte):
    """Le cifre di MNIST da Hugging Face: immagini (n, 28, 28) tra 0 e 1, ed etichette."""
    file = hf_hub_download("ylecun/mnist", f"mnist/{parte}-00000-of-00001.parquet", repo_type="dataset")
    tabella = pd.read_parquet(file)
    immagini = np.stack([np.array(Image.open(io.BytesIO(r["bytes"]))) for r in tabella["image"]])
    return torch.tensor(immagini, dtype=torch.float32) / 255, torch.tensor(tabella["label"].values)


# Il mini-CLIP del capitolo 19

NOMI = ["zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove"]
MODI = ["un {}", "il numero {}", "la cifra {}", "il {}", "una cifra: {}", "questo è un {}", "vedo un {}", "c'è un {}"]
COLORI = ["bianco su nero", "nero su bianco"]

lettere = sorted(set("abcdefghijklmnopqrstuvwxyzèé ,':"))
stoi = {c: i + 1 for i, c in enumerate(lettere)}           # lo 0 resta per il riempitivo
TT = 40                                                    # lunghezza massima di una frase

def codifica(frasi):
    """Le frasi diventano righe di indici, più la lunghezza vera di ciascuna."""
    X = torch.zeros(len(frasi), TT, dtype=torch.long)
    L = torch.zeros(len(frasi), dtype=torch.long)
    for i, f in enumerate(frasi):
        X[i, :len(f)] = torch.tensor([stoi[c] for c in f])
        L[i] = len(f)
    return X, L

def prepara(X, inverti):
    """Inverte i colori dove richiesto e porta i pixel tra -1 e 1."""
    X = torch.where(inverti.view(-1, 1, 1), 1 - X, X)
    return ((X - 0.5) / 0.5).unsqueeze(1)

def descrivi(cifre, inverti):
    return [random.choice(MODI).format(NOMI[c]) + " " + COLORI[int(v)]
            for c, v in zip(cifre.tolist(), inverti.tolist())]


class Occhio(nn.Module):
    """La CNN della sezione 2, che invece di 10 punteggi restituisce un vettore."""
    def __init__(self, D=64):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.uscita = nn.Linear(32 * 7 * 7, D)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return self.uscita(x.flatten(1))

class Lettore(nn.Module):
    """Un piccolo GPT a caratteri: il vettore della frase è quello dell'ultimo carattere."""
    def __init__(self, D=64, teste=4, strati=2):
        super().__init__()
        from minigpt import Blocco                           # serve solo qui: chi usa carica_mnist non ha bisogno di minigpt.py
        self.embedding = nn.Embedding(len(stoi) + 1, D)
        self.posizione = nn.Embedding(TT, D)
        self.blocchi = nn.Sequential(*[Blocco(D, teste, 0.0, T=TT) for _ in range(strati)])
        self.norma = nn.LayerNorm(D)
        self.uscita = nn.Linear(D, D)

    def forward(self, X, L):
        x = self.embedding(X) + self.posizione(torch.arange(X.shape[1]))
        x = self.norma(self.blocchi(x))
        return self.uscita(x[torch.arange(len(X)), L - 1])   # l'ultimo carattere vero di ogni frase

class MiniClip(nn.Module):
    def __init__(self):
        super().__init__()
        self.occhio = Occhio()
        self.lettore = Lettore()
        self.scala = nn.Parameter(torch.tensor(2.66))        # e^2,66 ≈ 14, cioè 1 / 0,07

    def immagini(self, X):
        return F.normalize(self.occhio(X), dim=1)             # vettori di lunghezza 1

    def frasi(self, X, L):
        return F.normalize(self.lettore(X, L), dim=1)

    def forward(self, img, X, L):
        return self.scala.exp() * self.immagini(img) @ self.frasi(X, L).T   # (B, B) similarità

