# Vendite giornaliere SIMULATE di un negozio di abbigliamento, dal 1° gennaio 2023
# al 31 dicembre 2025. I numeri sono inventati: servono a esercitarsi su un andamento
# realistico, non descrivono un negozio vero.
import datetime as dt
import math
import random

SETTIMANA = [0.85, 0.80, 0.85, 0.90, 1.05, 1.45, 0.70]   # da lunedì a domenica
CHIUSO = [(1, 1), (8, 15), (12, 25), (12, 26)]           # i giorni di chiusura
INIZIO = dt.date(2023, 1, 1)


def media_attesa(g):
    """Quanti pezzi ci si aspetta di vendere il giorno g, senza il caso."""
    if (g.month, g.day) in CHIUSO:
        return 0.0
    base = 120 + 20 * (g - INIZIO).days / 365      # il negozio cresce di 20 pezzi l'anno
    anno = 1 + 0.15 * math.cos(2 * math.pi * (g.timetuple().tm_yday - 350) / 365)  # inverno
    fattore = SETTIMANA[g.weekday()]
    if (g.month == 1 and g.day >= 5) or g.month == 7:
        fattore *= 1.35                            # i saldi
    if g.month == 12 and 8 <= g.day <= 24:
        fattore *= 1.6                             # i regali di Natale
    return base * anno * fattore


def poisson(caso, media):
    # estrazione da una distribuzione di Poisson (algoritmo di Knuth, a pezzi per medie grandi)
    totale = 0
    while media > 0:
        m = min(media, 30.0)
        limite, k, p = math.exp(-m), 0, 1.0
        while True:
            p *= caso.random()
            if p <= limite:
                break
            k += 1
        totale += k
        media -= m
    return totale


if __name__ == "__main__":
    caso = random.Random(2026)
    with open("vendite.csv", "w", encoding="utf-8") as f:
        f.write("data,pezzi\n")
        for i in range(1096):
            g = INIZIO + dt.timedelta(days=i)
            umore = caso.gammavariate(40, 1 / 40)  # giornate migliori o peggiori del previsto
            f.write(f"{g.isoformat()},{poisson(caso, media_attesa(g) * umore)}\n")
