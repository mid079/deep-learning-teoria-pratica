"""Figure schematiche del capitolo 1 disegnate con matplotlib:
1.6 regressione lineare, 1.7 matrice di confusione, 1.8 clustering,
1.9 riduzione della dimensionalità, 1.10 validazione incrociata, 1.11 SVM.
Uso: python genera_figure.py  (salva i PNG nella cartella corrente)"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse

BLU, ARANCIO, VERDE, GRIGIO = "#4C72B0", "#DD8452", "#55A868", "#8C8C8C"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(2026)              # lo stesso seme di tutto il libro

def assi_puliti(ax, xl="", yl=""):
    ax.set_xticks([]); ax.set_yticks([])        # schemi: niente numeri sugli assi
    ax.set_xlabel(xl); ax.set_ylabel(yl, rotation=0, labelpad=12)

# ---------- Figura 1.6: la retta che meglio descrive i punti ----------
x = np.sort(rng.uniform(1, 9, 12))
y = 1.2 * x + 2 + rng.normal(0, 1.6, 12)
w, b = np.polyfit(x, y, 1)                      # la retta dei minimi quadrati
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.scatter(x, y, color=BLU, s=50, zorder=3)
xx = np.array([0.5, 9.5]); ax.plot(xx, w * xx + b, color=ARANCIO, lw=2.5)
for i in np.argsort(-abs(y - (w * x + b)))[:3]:                            # tre errori, dal punto alla retta
    ax.plot([x[i], x[i]], [y[i], w * x[i] + b], ls="--", color=GRIGIO, lw=1.2)
ax.text(7.2, w * 9.3 + b + 0.6, r"$\hat{y} = wx + b$", fontsize=15, color=ARANCIO)
assi_puliti(ax, "x", "y"); ax.grid(alpha=0.2)
fig.savefig("figura_1_6.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------- Figura 1.7: matrice di confusione del filtro antispam ----------
fig, ax = plt.subplots(figsize=(6, 5))
celle = {(0, 0): ("TP = 40", "veri positivi", "#D5EBD9"),
         (0, 1): ("FN = 10", "falsi negativi", "#F8DCC8"),
         (1, 0): ("FP = 5", "falsi positivi", "#F8DCC8"),
         (1, 1): ("TN = 45", "veri negativi", "#D5EBD9")}
for (r, c), (sigla, nome, colore) in celle.items():
    ax.add_patch(Rectangle((c, 1 - r), 1, 1, facecolor=colore, edgecolor="black", lw=1.5))
    ax.text(c + 0.5, 1.58 - r, sigla, ha="center", va="center", fontsize=20, weight="bold")
    ax.text(c + 0.5, 1.32 - r, nome, ha="center", va="center", fontsize=12)
for c, t in enumerate(["Prevista SPAM", "Prevista NON SPAM"]):
    ax.text(c + 0.5, 2.08, t, ha="center", va="bottom", fontsize=13)
for r, t in enumerate(["Vera SPAM", "Vera NON SPAM"]):
    ax.text(-0.06, 1.5 - r, t, ha="right", va="center", rotation=90, fontsize=13)
ax.set_xlim(-0.2, 2.02); ax.set_ylim(-0.02, 2.25); ax.axis("off"); ax.set_aspect("equal")
fig.savefig("figura_1_7.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------- Figura 1.8: clustering, prima e dopo ----------
centri = np.array([[2, 2], [6.5, 3], [4, 7]])
gruppi = [c + rng.normal(0, 0.8, (20, 2)) for c in centri]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.5))
for g in gruppi:
    a1.scatter(g[:, 0], g[:, 1], color=GRIGIO, s=35)
for g, col in zip(gruppi, [BLU, ARANCIO, VERDE]):
    a2.scatter(g[:, 0], g[:, 1], color=col, s=35)
    m = g.mean(0); r = 2.6 * g.std(0)           # un contorno tratteggiato per gruppo
    a2.add_patch(Ellipse(m, 2 * r[0], 2 * r[1], fill=False, ls="--", color=col, lw=1.5))
    a2.scatter(*m, marker="x", color="black", s=120, lw=2.5, zorder=4)
for a, t in ((a1, "prima"), (a2, "dopo")):
    a.set_title(t); assi_puliti(a); a.grid(alpha=0.2)
    a.set_xlim(-0.5, 9.5); a.set_ylim(-0.5, 9.5)
fig.savefig("figura_1_8.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------- Figura 1.9: da tre a due dimensioni con la PCA ----------
n = 30
t = np.concatenate([rng.normal(-1.3, 0.6, n), rng.normal(1.3, 0.6, n)])
s = rng.normal(0, 0.5, 2 * n)
d1, d2 = np.array([1, 0.8, 0.5]), np.array([-0.5, 0.6, 0.2])
P = np.outer(t, d1) + np.outer(s, d2) + rng.normal(0, 0.15, (2 * n, 3))
col = [BLU] * n + [ARANCIO] * n
Pc = P - P.mean(0)
U, S, Vt = np.linalg.svd(Pc, full_matrices=False)   # le due direzioni principali
Z = Pc @ Vt[:2].T
fig = plt.figure(figsize=(11, 4.8))
a1 = fig.add_subplot(1, 2, 1, projection="3d")
a1.scatter(*P.T, c=col, s=25, depthshade=False)
g1, g2 = np.meshgrid(np.linspace(-3.2, 3.2, 2), np.linspace(-1.5, 1.5, 2))
piano = P.mean(0) + g1[..., None] * Vt[0] + g2[..., None] * Vt[1]
a1.plot_surface(piano[..., 0], piano[..., 1], piano[..., 2], color="#AFC8E8", alpha=0.35)
a1.set_xticklabels([]); a1.set_yticklabels([]); a1.set_zticklabels([])
a1.set_title("3 dimensioni", y=-0.08)
a2 = fig.add_subplot(1, 2, 2)
a2.scatter(Z[:, 0], Z[:, 1], c=col, s=30); assi_puliti(a2); a2.grid(alpha=0.2)
a2.set_title("2 dimensioni", y=-0.12)
fig.text(0.5, 0.55, "PCA", ha="center", fontsize=15, weight="bold")
fig.patches.append(plt.Arrow(0.45, 0.5, 0.1, 0, width=0.06, transform=fig.transFigure, color=GRIGIO))
fig.savefig("figura_1_9.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------- Figura 1.10: validazione incrociata con k = 5 ----------
fig, ax = plt.subplots(figsize=(8, 3.6))
for giro in range(5):
    y0 = 4 - giro
    for blocco in range(5):
        val = blocco == 4 - giro                 # il blocco di validazione si sposta a sinistra
        ax.add_patch(Rectangle((blocco, y0), 0.95, 0.75, facecolor=ARANCIO if val else "#AFC8E8",
                               edgecolor="white"))
    ax.text(-0.15, y0 + 0.37, f"Giro {giro + 1}", ha="right", va="center")
ax.add_patch(Rectangle((0.6, -0.8), 0.3, 0.3, facecolor="#AFC8E8"))
ax.text(1.0, -0.65, "addestramento", va="center")
ax.add_patch(Rectangle((2.9, -0.8), 0.3, 0.3, facecolor=ARANCIO))
ax.text(3.3, -0.65, "validazione", va="center")
ax.set_xlim(-1.1, 5); ax.set_ylim(-0.9, 4.85); ax.axis("off")
fig.savefig("figura_1_10.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------- Figura 1.11: la SVM, il confine e il margine ----------
# coordinate ruotate: d = distanza dal confine (lungo u), l = posizione lungo il confine (lungo v)
u = np.array([1, 1]) / np.sqrt(2); v = np.array([-1, 1]) / np.sqrt(2)
o = np.array([3.0, 3.0])                          # un punto del confine x + y = 6
M = 0.9                                           # metà margine
def punto(d, l): return o + d * u + l * v
def classe(lato):
    pts = []
    while len(pts) < 13:                          # punti fuori dal margine, non troppo vicini tra loro
        p = (lato * (M + 0.4 + min(rng.exponential(0.8), 2.0)), rng.uniform(-2.2, 2.2))
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > 0.5 for q in pts): pts.append(p)
    return pts
supporto = [(-M, -1.0), (-M, 1.2), (M, 0.1)]      # i tre vettori di supporto, sul margine
A = np.array([punto(*p) for p in classe(-1) + supporto[:2]])
B = np.array([punto(*p) for p in classe(+1) + supporto[2:]])
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.scatter(A[:, 0], A[:, 1], color=BLU, s=55, zorder=3)
ax.scatter(B[:, 0], B[:, 1], color=ARANCIO, marker="s", s=55, zorder=3)
for d, st, c in ((0, "-", "black"), (-M, "--", GRIGIO), (M, "--", GRIGIO)):
    p, q = punto(d, -3.6), punto(d, 3.6)
    ax.plot([p[0], q[0]], [p[1], q[1]], ls=st, color=c, lw=2 if d == 0 else 1.3)
for p in supporto:
    ax.scatter(*punto(*p), s=280, facecolors="none", edgecolors="black", lw=1.8, zorder=4)
ax.annotate("", xy=punto(M, -2.9), xytext=punto(-M, -2.9), arrowprops=dict(arrowstyle="<->", lw=1.5))
ax.text(*(punto(M, -2.9) + np.array([0.15, -0.25])), "margine")
ax.text(*punto(0, 4.5), "confine", rotation=-45, ha="center", va="center")
etichetta = punto(-2.6, 3.9)
ax.text(*(etichetta + np.array([-0.3, 0.1])), "vettori di supporto", ha="left", va="bottom")
for p in supporto:
    q = punto(*p)
    ax.annotate("", xy=q + 0.3 * (etichetta - q) / np.linalg.norm(etichetta - q), xytext=etichetta,
                arrowprops=dict(arrowstyle="->", color="black", lw=1))
assi_puliti(ax); ax.set_aspect("equal")
x0, x1 = ax.get_xlim(); ax.set_xlim(min(x0, etichetta[0] - 0.6), x1)
fig.savefig("figura_1_11.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("fatto")
