"""La U-Net del capitolo 21: indovina il rumore in un'immagine sporca."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def tempo_sinusoidale(t, D=64):
    """Ogni passo t diventa D numeri: seni e coseni a frequenze sempre più basse."""
    i = torch.arange(D // 2)
    frequenze = torch.exp(-math.log(10000) * 2 * i / D)    # da 1 fino a circa 1/10000
    angoli = t.float()[:, None] * frequenze[None, :]
    return torch.cat([angoli.sin(), angoli.cos()], dim=1)


class BloccoConv(nn.Module):
    """Due convoluzioni 3×3; in mezzo riceve la condizione (tempo e frase)."""
    def __init__(self, entrata, uscita, E=128):
        super().__init__()
        self.c1 = nn.Conv2d(entrata, uscita, 3, padding=1)
        self.n1 = nn.GroupNorm(8, uscita)
        self.c2 = nn.Conv2d(uscita, uscita, 3, padding=1)
        self.n2 = nn.GroupNorm(8, uscita)
        self.cond = nn.Linear(E, uscita)                   # un numero da aggiungere a ogni canale
        self.salto = nn.Conv2d(entrata, uscita, 1) if entrata != uscita else nn.Identity()

    def forward(self, x, e):
        h = F.silu(self.n1(self.c1(x)))
        h = h + self.cond(e)[:, :, None, None]             # la condizione sposta ogni canale
        h = F.silu(self.n2(self.c2(h)))
        return h + self.salto(x)                           # connessione residua


class UNet(nn.Module):
    def __init__(self, C=32, E=128):
        super().__init__()
        self.tempo = nn.Sequential(nn.Linear(64, E), nn.SiLU(), nn.Linear(E, E))
        self.testo = nn.Linear(64, E)                      # il vettore della frase (sezione 3)
        self.inizio = nn.Conv2d(1, C, 3, padding=1)
        self.giu1 = BloccoConv(C, C, E)                    # 28 × 28
        self.giu2 = BloccoConv(C, 2 * C, E)                # 14 × 14
        self.mezzo = BloccoConv(2 * C, 2 * C, E)           # 7 × 7
        self.su2 = BloccoConv(4 * C, C, E)                 # 14 × 14, con la scorciatoia da giu2
        self.su1 = BloccoConv(2 * C, C, E)                 # 28 × 28, con la scorciatoia da giu1
        self.fine = nn.Conv2d(C, 1, 3, padding=1)

    def forward(self, x, t, c):
        e = self.tempo(tempo_sinusoidale(t)) + self.testo(c)   # tempo e frase in un solo vettore
        h1 = self.giu1(self.inizio(x), e)
        h2 = self.giu2(F.avg_pool2d(h1, 2), e)
        m = self.mezzo(F.avg_pool2d(h2, 2), e)
        u2 = self.su2(torch.cat([F.interpolate(m, scale_factor=2), h2], dim=1), e)
        u1 = self.su1(torch.cat([F.interpolate(u2, scale_factor=2), h1], dim=1), e)
        return self.fine(u1)                               # un'immagine di rumore, 1 × 28 × 28
