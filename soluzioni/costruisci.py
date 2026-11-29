import json
URL = "https://raw.githubusercontent.com/mid079/deep-learning-teoria-pratica/main"
def nb(celle):
    cells = []
    for tipo, testo in celle:
        src = testo.strip("\n").split("\n")
        src = [l + "\n" for l in src[:-1]] + [src[-1]]
        c = {"cell_type": tipo, "metadata": {}, "source": src}
        if tipo == "code": c.update(execution_count=None, outputs=[])
        cells.append(c)
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
DATI = f'''!wget -q {URL}/dati/pinocchio.txt
import torch, math
import torch.nn as nn
import torch.nn.functional as F
testo = open("pinocchio.txt", encoding="utf-8").read()
caratteri = sorted(set(testo)); V = len(caratteri)
stoi = {{c: i for i, c in enumerate(caratteri)}}
itos = {{i: c for i, c in enumerate(caratteri)}}
n = int(0.9 * len(testo)); train, val = testo[:n], testo[n:]'''
BENGIO = '''K = 3
def esempi(t):
    numeri = [stoi[c] for c in t]
    return torch.tensor([numeri[i - K:i] for i in range(K, len(numeri))]), torch.tensor(numeri[K:])
Xtr, Ytr = esempi(train); Xva, Yva = esempi(val)

def valuta(m):
    m.eval()
    with torch.no_grad():
        r = (round(F.cross_entropy(m(Xtr), Ytr).item(), 4), round(F.cross_entropy(m(Xva), Yva).item(), 4))
    m.train(); return r

class Bengio(nn.Module):
    def __init__(self, V, K, D, H, dropout=0.0, norm=False):
        super().__init__()
        self.K, self.D = K, D
        self.embedding = nn.Embedding(V, D)
        self.nascosto = nn.Linear(K * D, H)
        self.norm = nn.LayerNorm(H) if norm else nn.Identity()
        self.drop = nn.Dropout(dropout)
        self.uscita = nn.Linear(H, V)
    def forward(self, X):
        e = self.embedding(X)
        h = torch.tanh(self.norm(self.nascosto(e.view(-1, self.K * self.D))))
        return self.uscita(self.drop(h))

def addestra(m, ott, passi=20000, B=64, programma=None):
    for passo in range(passi):
        if programma is not None:
            for gruppo in ott.param_groups:
                gruppo["lr"] = programma(passo)
        ix = torch.randint(0, len(Xtr), (B,))
        L = F.cross_entropy(m(Xtr[ix]), Ytr[ix])
        ott.zero_grad(); L.backward(); ott.step()'''
T = {}
T[2] = [("markdown", "# Capitolo 2 — Soluzioni degli esercizi"), ("code", DATI),
 ("markdown", "## Esercizio 1"), ("code", '''a = torch.tensor([1., -2., 3.])
b = torch.tensor([4., 0., -1.])
print(a + b, 2 * a, a @ b)'''),
 ("markdown", "## Esercizio 2"), ("code", '''A = torch.tensor([[1., 0., 2.], [0., 1., -1.]])
B = torch.tensor([[1., 2.], [3., 4.], [0., 1.]])
print(A @ B, (A @ B).shape)
print((B @ A).shape)   # si può calcolare, ma è 3 x 3'''),
 ("markdown", "## Esercizio 3"), ("code", '''onehot = F.one_hot(torch.tensor([stoi[c] for c in "ciao"]), num_classes=V)
print(onehot.shape, onehot.sum().item(), (onehot == 0).sum().item())'''),
 ("markdown", "## Esercizio 4"), ("code", '''E = torch.randn(V, 5)
v = F.one_hot(torch.tensor(stoi["a"]), num_classes=V).float()
print((v @ E).shape, torch.allclose(v @ E, E[stoi["a"]]))'''),
 ("markdown", "## Esercizio 5"), ("code", '''print(testo.count("a"), testo.count("e"), testo.count("Pinocchio"), testo.count("\\n"))
from collections import Counter
print(Counter(testo).most_common(6))'''),
 ("markdown", "## Esercizio 6"), ("code", '''def codifica(s): return [stoi[c] for c in s]
def decodifica(numeri): return "".join(itos[i] for i in numeri)
frase = "Il gatto e la volpe"
print(decodifica(codifica(frase)) == frase)
try:
    codifica("scrivimi a pinocchio@legno.it")
except KeyError as errore:
    print("KeyError:", errore)   # il carattere @ non è nel vocabolario''')]
T[3] = [("markdown", "# Capitolo 3 — Soluzioni degli esercizi"), ("code", DATI + '''
N = torch.zeros((V, V))
for a, b in zip(train, train[1:]):
    N[stoi[a], stoi[b]] += 1
def perdita(t, P):
    return -sum(math.log(P[stoi[a], stoi[b]]) for a, b in zip(t, t[1:])) / (len(t) - 1)'''),
 ("markdown", "## Esercizio 1"), ("code", '''valori, posizioni = N.flatten().topk(5)
for v, p in zip(valori, posizioni):
    print(repr(itos[p.item() // V]), repr(itos[p.item() % V]), int(v.item()))'''),
 ("markdown", "## Esercizio 2"), ("code", '''riga = N[stoi["z"]]
valori, posizioni = riga.topk(5)
print([(itos[p.item()], int(v.item())) for v, p in zip(valori, posizioni)])'''),
 ("markdown", "## Esercizio 3"), ("code", '''for alfa in [0.01, 0.1, 0.5, 1, 5]:
    P = (N + alfa) / (N + alfa).sum(1, keepdim=True)
    print(alfa, round(perdita(train, P), 4), round(perdita(val, P), 4))'''),
 ("markdown", "## Esercizio 4"), ("code", '''P = (N + 1) / (N + 1).sum(1, keepdim=True)
for parola in ["legno", "lgeno"]:
    print(parola, round(sum(-math.log(P[stoi[a], stoi[b]]) for a, b in zip(parola, parola[1:])), 3))'''),
 ("markdown", "## Esercizio 5"), ("code", '''P = N / N.sum(1, keepdim=True)
g = torch.Generator().manual_seed(2027)
ix = stoi['L']; risultato = ['L']
for _ in range(300):
    ix = torch.multinomial(P[ix], num_samples=1, generator=g).item()
    risultato.append(itos[ix])
print("".join(risultato))''')]
T[4] = [("markdown", "# Capitolo 4 — Soluzioni degli esercizi"),
 ("markdown", "## Esercizio 1"), ("code", '''w = 1.0
derivata = 2 * (w - 3)
print(derivata, w - 0.1 * derivata)'''),
 ("markdown", "## Esercizio 2"), ("code", '''import numpy as np
x = np.array([0.5, 0.8, 1.0]); y = np.array([1.15, 1.65, 2.15])
def dL(w): return np.mean(-2 * x * (y - w * x))
w_minimo = (x * y).sum() / (x * x).sum()
print(w_minimo)
for lr in [0.05, 0.5, 1.5, 2.5]:
    w, passi = 0.0, 0
    while abs(w - w_minimo) > 0.01 and passi < 1000:
        w -= lr * dL(w)
        passi += 1
    print(lr, passi, w)'''),
 ("markdown", "## Esercizio 3"), ("code", '''import torch
y_vero = torch.tensor([0., 1., 0.])
for z in [[1., 1., 1.], [3., 0., 0.]]:
    p = torch.softmax(torch.tensor(z), dim=0)
    print(p, -torch.log(p[1]).item(), p - y_vero)'''),
 ("markdown", "## Esercizio 4\n\nStesso addestramento del capitolo, con tre learning rate. Qui usiamo l'indicizzazione al posto del prodotto con la matrice one-hot: il risultato è identico, ma molto più veloce."),
 ("code", DATI + '''
Xi = torch.tensor([stoi[c] for c in train[:-1]]); Yi = torch.tensor([stoi[c] for c in train[1:]])
Xv = torch.tensor([stoi[c] for c in val[:-1]]);   Yv = torch.tensor([stoi[c] for c in val[1:]])
for lr in [10, 100, 300]:
    W = torch.zeros(V, V)
    for passo in range(1001):
        P = torch.softmax(W[Xi], dim=1)
        G = P.clone(); G[torch.arange(len(Yi)), Yi] -= 1          # P - Y
        dW = torch.zeros(V, V).index_add_(0, Xi, G) / len(Xi)     # X^T (P - Y) / n
        W -= lr * dW
    print(lr, round(F.cross_entropy(W[Xi], Yi).item(), 4), round(F.cross_entropy(W[Xv], Yv).item(), 4))''')]
T[5] = [("markdown", "# Capitolo 5 — Soluzioni degli esercizi"), ("code", f'''!wget -q {URL}/motore.py
import math
from motore import Valore'''),
 ("markdown", "## Esercizio 1"), ("code", '''a, b, c = Valore(2.0), Valore(-1.0), Valore(3.0)
L = (a + b) * c; L.indietro()
print(L.dato, a.grad, b.grad, c.grad)'''),
 ("markdown", "## Esercizio 2"), ("code", '''a = Valore(3.0)
L = a * a + a; L.indietro()
print(L.dato, a.grad)'''),
 ("markdown", "## Esercizio 3"), ("code", '''x = Valore(0.5); t = x.tanh(); t.indietro()
print(t.dato, x.grad, 1 - math.tanh(0.5) ** 2)'''),
 ("markdown", "## Esercizio 4"), ("code", '''x = Valore(2.0); L = x ** 3 - 4 * x; L.indietro()
f = lambda v: v ** 3 - 4 * v
h = 1e-4
print(x.grad, (f(2 + h) - f(2 - h)) / (2 * h))'''),
 ("markdown", "## Esercizio 5"), ("code", '''def sin(self):
    out = Valore(math.sin(self.dato), (self,), "sin")
    def _indietro():
        self.grad += math.cos(self.dato) * out.grad
    out._indietro = _indietro
    return out
Valore.sin = sin

x = Valore(1.0); y = x.sin(); y.indietro()
h = 1e-4
print(y.dato, x.grad, (math.sin(1 + h) - math.sin(1 - h)) / (2 * h))''')]
T[6] = [("markdown", "# Capitolo 6 — Soluzioni degli esercizi"), ("code", f'''!wget -q {URL}/motore.py
import random
from motore import Valore

def xor(H, attivazione, lr=0.2, passi=501):
    dati = [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]
    casuale = random.Random(2026)
    def nuovo(): return Valore(casuale.uniform(-1, 1))
    W1 = [[nuovo() for _ in range(H)] for _ in range(2)]
    b1 = [nuovo() for _ in range(H)]; W2 = [nuovo() for _ in range(H)]; b2 = nuovo()
    parametri = [p for riga in W1 for p in riga] + b1 + W2 + [b2]
    def rete(x):
        h = [getattr(x[0] * W1[0][j] + x[1] * W1[1][j] + b1[j], attivazione)() for j in range(H)]
        return sum((h[j] * W2[j] for j in range(H)), b2)
    for passo in range(passi):
        L = Valore(0.0)
        for x, y in dati: L = L + (rete(x) - y) ** 2
        L = L * 0.25
        for p in parametri: p.grad = 0.0
        L.indietro()
        for p in parametri: p.dato -= lr * p.grad
    return round(L.dato, 4), [round(rete(x).dato, 3) for x, y in dati]'''),
 ("markdown", "`getattr(oggetto, nome)` prende il metodo che si chiama `nome`: così la stessa funzione prova sia `tanh` sia `relu`.\n\n## Esercizio 1"),
 ("code", '''print(xor(2, "tanh"))
print(xor(1, "tanh"))'''),
 ("markdown", "## Esercizio 3"), ("code", 'print(xor(3, "relu"))'),
 ("markdown", "## Esercizio 4"), ("code", 'print(0.25 ** 5, 0.25 ** 10)'),
 ("markdown", "## Esercizio 5"), ("code", '''def parametri(V, K, D, H):
    return V * D + (K * D) * H + H + H * V + V
print(parametri(69, 4, 8, 50), parametri(69, 3, 5, 30))''')]
T[7] = [("markdown", "# Capitolo 7 — Soluzioni degli esercizi"), ("code", DATI + "\n" + BENGIO),
 ("markdown", "## Esercizio 1"), ("code", '''x = torch.tensor(2.0, requires_grad=True)
y = x ** 3 + 2 * x; y.backward()
print(y.item(), x.grad.item())'''),
 ("markdown", "## Esercizio 2"), ("code", '''t = torch.zeros(64, 3, 10)
print(t.view(-1, 30).shape, t.view(64, -1).shape)
try:
    t.view(-1, 7)
except RuntimeError as errore:
    print(errore)'''),
 ("markdown", "## Esercizio 3"), ("code", 'print(sum(p.numel() for p in Bengio(V, K, 10, 200).parameters()))'),
 ("markdown", "## Esercizio 4 (circa un minuto)"), ("code", '''for H in [50, 100, 200, 400]:
    torch.manual_seed(2026)
    m = Bengio(V, K, 10, H)
    addestra(m, torch.optim.SGD(m.parameters(), lr=0.2), passi=20001)
    print(H, sum(p.numel() for p in m.parameters()), valuta(m))'''),
 ("markdown", "## Esercizio 5"), ("code", '''import matplotlib.pyplot as plt
torch.manual_seed(2026)
m = Bengio(V, K, 2, 200)
addestra(m, torch.optim.SGD(m.parameters(), lr=0.2), passi=20001)
print(valuta(m))

E = m.embedding.weight.detach()
plt.figure(figsize=(8, 8))
plt.scatter(E[:, 0], E[:, 1], s=200, color="lightblue")
for i in range(V):
    etichetta = {" ": "␣", "\\n": "⏎"}.get(itos[i], itos[i])
    plt.text(E[i, 0], E[i, 1], etichetta, ha="center", va="center")
plt.grid(True)
plt.show()''')]
T[8] = [("markdown", "# Capitolo 8 — Soluzioni degli esercizi"), ("code", DATI + "\n" + BENGIO),
 ("markdown", "## Esercizio 1"), ("code", '''def loss_iniziale(H, scala_uscita):
    g = torch.Generator().manual_seed(2026); D = 10
    C = torch.randn((V, D), generator=g)
    W1 = torch.randn((K * D, H), generator=g)
    W2 = torch.randn((H, V), generator=g) * scala_uscita
    z = torch.tanh(C[Xtr[:1000]].view(-1, K * D) @ W1) @ W2
    return round(F.cross_entropy(z, Ytr[:1000]).item(), 2), round(z.std().item(), 2)
for H in [50, 200, 800]:
    print(H, loss_iniziale(H, 1.0), loss_iniziale(H, 0.01))'''),
 ("markdown", "## Esercizio 2"), ("code", '''g = torch.Generator().manual_seed(2026)
x = torch.randn(1000, 300, generator=g)
for scala in [1.0, 300 ** -0.5]:
    z = x @ (torch.randn(300, 200, generator=g) * scala)
    print(round(scala, 4), round(z.std().item(), 3), round((torch.tanh(z).abs() > 0.99).float().mean().item(), 3))'''),
 ("markdown", "## Esercizio 3"), ("code", '''def coseno(passo):
    return 0.02 + 0.5 * (0.2 - 0.02) * (1 + math.cos(math.pi * passo / 20000))
torch.manual_seed(2026)
m = Bengio(V, K, 10, 200)
addestra(m, torch.optim.SGD(m.parameters(), lr=0.2), programma=coseno)
print(valuta(m))'''),
 ("markdown", "## Esercizi 4 e 5 (qualche minuto)"), ("code", '''import copy
Xp, Yp = Xtr[:20000], Ytr[:20000]
def addestra_poco(m, ott):
    migliore, passo_migliore = float("inf"), None
    for passo in range(20001):
        ix = torch.randint(0, len(Xp), (64,))
        L = F.cross_entropy(m(Xp[ix]), Yp[ix])
        ott.zero_grad(); L.backward(); ott.step()
        if passo % 2000 == 0:
            m.eval()
            with torch.no_grad(): lv = F.cross_entropy(m(Xva), Yva).item()
            m.train()
            if lv < migliore: migliore, passo_migliore = lv, passo
    return round(migliore, 3), passo_migliore, round(lv, 3)

torch.manual_seed(2026)
m = Bengio(V, K, 24, 1000)
print("weight decay 0,1:", addestra_poco(m, torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)))

torch.manual_seed(2026)
m = Bengio(V, K, 24, 1000, dropout=0.5)
addestra_poco(m, torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0))
with torch.no_grad():
    print("senza eval:", F.cross_entropy(m(Xva), Yva).item(), F.cross_entropy(m(Xva), Yva).item())
m.eval()
with torch.no_grad():
    print("con eval:", F.cross_entropy(m(Xva), Yva).item())''')]
RIC = '''dati = torch.tensor([stoi[c] for c in testo])
n = int(0.9 * len(dati)); tr, va = dati[:n], dati[n:]
T = 128
def finestre(B=32):
    ix = torch.randint(0, len(tr) - T - 1, (B,))
    return torch.stack([tr[i:i + T] for i in ix]), torch.stack([tr[i + 1:i + T + 1] for i in ix])
nv = (len(va) - 1) // T
Xva = va[:nv * T].view(nv, T); Yva = va[1:nv * T + 1].view(nv, T)

class Ricorrente(nn.Module):
    def __init__(self, V, tipo="rnn", D=32, H=256, dropout=0.0):
        super().__init__()
        tipi = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
        self.embedding = nn.Embedding(V, D)
        self.drop = nn.Dropout(dropout)
        self.rete = tipi[tipo](D, H, batch_first=True)
        self.uscita = nn.Linear(H, V)
    def forward(self, X, stato=None):
        h, stato = self.rete(self.drop(self.embedding(X)), stato)
        return self.uscita(self.drop(h)), stato

def valuta(m):
    m.eval()
    with torch.no_grad():
        z, _ = m(Xva)
        L = F.cross_entropy(z.reshape(-1, V), Yva.reshape(-1)).item()
    m.train(); return L'''
T[9] = [("markdown", "# Capitolo 9 — Soluzioni degli esercizi"), ("code", DATI + "\n" + RIC),
 ("markdown", "## Esercizio 1"), ("code", '''for w_h in [0.8, 0.95, 0.5]:
    h, t = 0.0, 0
    for x in [1] + [0] * 200:
        t += 1
        h = math.tanh(0.5 * x + w_h * h)
        if h < 0.1: break
    print(w_h, t)'''),
 ("markdown", "## Esercizio 2"), ("code", 'z = 0.5\nprint((1 - z) * (-0.4) + z * 0.6)'),
 ("markdown", "## Esercizio 3 (qualche minuto)"), ("code", '''S = 8
def gioco(B, T, g):
    X = torch.randint(0, S, (B, T), generator=g); return X, X[:, 0]
class Memoria(nn.Module):
    def __init__(self, tipo, H=64):
        super().__init__()
        self.emb = nn.Embedding(S, 16)
        self.rete = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[tipo](16, H, batch_first=True)
        self.out = nn.Linear(H, S)
    def forward(self, X):
        h, _ = self.rete(self.emb(X)); return self.out(h[:, -1])
def prova(tipo, T, passi=3000):
    torch.manual_seed(2026); g = torch.Generator().manual_seed(2026)
    m = Memoria(tipo); ott = torch.optim.Adam(m.parameters(), lr=1e-3)
    Xt, Yt = gioco(1000, T, torch.Generator().manual_seed(1))
    for passo in range(passi + 1):
        X, Y = gioco(64, T, g); L = F.cross_entropy(m(X), Y)
        ott.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); ott.step()
    with torch.no_grad(): return (m(Xt).argmax(1) == Yt).float().mean().item()
for T_gioco in [15, 20, 25]:
    print(T_gioco, prova("rnn", T_gioco))'''),
 ("markdown", "## Esercizio 4 (qualche minuto)"), ("code", '''def prova_clip(ottimizzatore, lr, clip, passi):
    torch.manual_seed(2026)
    m = Ricorrente(V)
    ott = ottimizzatore(m.parameters(), lr=lr)
    massimo = 0.0
    for passo in range(passi + 1):
        X, Y = finestre()
        z, _ = m(X)
        L = F.cross_entropy(z.reshape(-1, V), Y.reshape(-1))
        ott.zero_grad(); L.backward()
        soglia = clip if clip is not None else float("inf")
        norma = torch.nn.utils.clip_grad_norm_(m.parameters(), soglia).item()
        massimo = max(massimo, norma)
        ott.step()
    return round(L.item(), 3), round(valuta(m), 4), round(massimo, 1)
print("SGD, senza clipping:", prova_clip(torch.optim.SGD, 1.0, None, 1000))
print("SGD, clipping 1:   ", prova_clip(torch.optim.SGD, 1.0, 1.0, 1000))
print("AdamW, senza clipping:", prova_clip(torch.optim.AdamW, 1e-2, None, 2000))'''),
 ("markdown", "## Esercizio 5\n\nServe il modello finale del capitolo, addestrato (circa dieci minuti su CPU)."), ("code", '''import copy
torch.manual_seed(2026)
m = Ricorrente(V, tipo="lstm", dropout=0.3)
ott = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01)
migliore, pesi_migliori = float("inf"), None
for passo in range(8001):
    for gruppo in ott.param_groups:
        gruppo["lr"] = 2e-3 if passo < 6000 else 2e-4
    X, Y = finestre(); z, _ = m(X)
    L = F.cross_entropy(z.reshape(-1, V), Y.reshape(-1))
    ott.zero_grad(); L.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); ott.step()
    if passo % 1000 == 0:
        lv = valuta(m)
        if lv < migliore: migliore, pesi_migliori = lv, copy.deepcopy(m.state_dict())
m.load_state_dict(pesi_migliori)

m.eval()
g = torch.Generator().manual_seed(2026)
risultato = "— "
with torch.no_grad():
    z, stato = m(torch.tensor([[stoi[c] for c in risultato]]))
    for _ in range(600):
        p = F.softmax(z[0, -1], dim=0)
        prossimo = torch.multinomial(p, num_samples=1, generator=g).item()
        risultato += itos[prossimo]
        z, stato = m(torch.tensor([[prossimo]]), stato)
print(risultato)'''),
 ("markdown", "## Esercizio 6"), ("code", '''D, H = 32, 256
blocco = H * D + H * H + 2 * H
print(3 * blocco + V * D + H * V + V)
print(sum(p.numel() for p in Ricorrente(V, tipo="gru").parameters()))''')]
for k, celle in T.items():
    json.dump(nb(celle), open(f"capitolo_{k:02d}.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", list(T))
