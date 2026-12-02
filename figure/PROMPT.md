# Le illustrazioni da generare

I grafici del libro sono prodotti dal codice dei capitoli e si trovano già in questa cartella. Gli schemi e le illustrazioni, invece, nascono da un prompt per un generatore di immagini. Il prompt chiede sempre un'immagine **senza testo**: lettere, numeri ed etichette si aggiungono in impaginazione, così restano corretti e leggibili.

Ogni immagine generata va salvata nella cartella del suo capitolo con il nome indicato, per esempio `capitolo_05/figura_5_1.png`.

| Figura | File | Stato |
|---|---|---|
| 2.1 | `capitolo_02/figura_2_1.png` | da generare |
| 2.2 | `capitolo_02/figura_2_2.png` | screenshot da rifare |
| 2.5 | `capitolo_02/figura_2_5.png` | da generare |
| 2.6 | `capitolo_02/figura_2_6.png` | da generare |
| 4.1 | `capitolo_04/figura_4_1.png` | da generare |
| 4.2 | `capitolo_04/figura_4_2.png` | da generare |
| 5.1 | `capitolo_05/figura_5_1.png` | da generare |
| 5.2 | `capitolo_05/figura_5_2.png` | variante della 5.1 |
| 6.3 | `capitolo_06/figura_6_3.png` | da generare |
| 6.4 | `capitolo_06/figura_6_4.png` | da generare |
| 9.1 | `capitolo_09/figura_9_1.png` | da generare |
| 9.2 | `capitolo_09/figura_9_2.png` | da generare |
| 13.1 | `capitolo_13/figura_13_1.png` | da generare |
| 13.2 | `capitolo_13/figura_13_2.png` | da generare |
| 18.1 | `capitolo_18/figura_18_1.png` | da generare |

---

## Capitolo 2 — Numeri in fila

### Figura 2.1 — La stessa informazione vista da noi e dal computer

> Illustrazione divisa in due metà verticali su sfondo bianco. A sinistra un gatto acciambellato su un divano, disegnato con tratto morbido e colori caldi. A destra lo stesso gatto ricostruito come una griglia di grandi pixel quadrati ben visibili, ogni quadrato di un colore piatto, con un effetto di ingrandimento su un angolo della griglia. Stile da libro divulgativo, pulito, nessun testo, nessun numero.

**In impaginazione:** sovrapporre a tre pixel ingranditi le terne RGB, per esempio (212, 160, 98).

### Figura 2.2 — Un nuovo notebook in Colab

Screenshot da rifare sull'interfaccia attuale di Google Colab: un notebook nuovo, vuoto, con la prima cella di codice. Riprende la Figura 3.2 della 1ª edizione.

### Figura 2.5 — Il prodotto matrice per vettore come livello di una rete

> Diagramma pulito su sfondo bianco: a sinistra tre cerchi in colonna, al centro nulla, a destra due cerchi in colonna. Ogni cerchio di sinistra è collegato con una linea sottile a ciascun cerchio di destra, per un totale di sei linee. Le tre linee che arrivano al primo cerchio di destra sono blu, le tre che arrivano al secondo sono arancioni. Stile da manuale tecnico, linee nette, nessun testo.

**In impaginazione:** nei cerchi di sinistra 1, 2, 3; in quelli di destra 5 e 11; sulle linee blu i pesi 1, 2, 0 e su quelle arancioni 0, 1, 3.

### Figura 2.6 — Tensori di rango 0, 1, 2 e 3

La figura della 1ª edizione (Figura 3.4) mostra tensori «da 1d a 6d» e non corrisponde più al testo: va rifatta.

> Quattro oggetti allineati da sinistra a destra su sfondo bianco, stile isometrico pulito con cubetti dai bordi sottili. Primo: un singolo cubetto. Secondo: una fila di cinque cubetti. Terzo: una griglia piatta di tre righe per cinque colonne di cubetti. Quarto: tre griglie identiche alla precedente impilate una dietro l'altra a formare un blocco. Colori tenui, un colore diverso per ogni oggetto, nessun testo.

**In impaginazione:** sotto ciascun oggetto «rango 0», «rango 1», «rango 2», «rango 3».

## Capitolo 4 — Il primo neurone

### Figura 4.1 — Struttura di un neurone biologico

> Illustrazione scientifica pulita di un neurone su sfondo bianco: a sinistra molti dendriti ramificati che convergono verso un corpo cellulare tondeggiante con il nucleo ben visibile, al centro un lungo assone orizzontale rivestito da segmenti di guaina, a destra le terminazioni ramificate dell'assone. Colori tenui, azzurro e lilla, stile da libro divulgativo, nessun testo.

**In impaginazione:** etichette «dendriti», «corpo cellulare», «assone», «terminazioni».

### Figura 4.2 — Il neurone artificiale

> Diagramma pulito su sfondo bianco: a sinistra tre piccoli cerchi in colonna, ciascuno collegato da una freccia sottile a un grande cerchio centrale; lo spessore delle tre frecce è diverso, una spessa, una media, una sottile. Il grande cerchio è diviso verticalmente in due metà, la sinistra azzurra e la destra arancione. Dal grande cerchio parte verso destra una sola freccia che termina in un piccolo cerchio. Stile da manuale tecnico, nessun testo.

**In impaginazione:** x₁, x₂, x₃ nei cerchi di sinistra, w₁, w₂, w₃ sulle frecce, «Σ + b» nella metà azzurra, «f» in quella arancione, ŷ nel cerchio di destra.

## Capitolo 5 — Il motore

### Figura 5.1 — Il grafo computazionale di L = (a · b + c) · f

> Diagramma pulito su sfondo bianco, che si legge da sinistra a destra. A sinistra quattro piccoli cerchi azzurri disposti in colonna. I primi due sono collegati con frecce a un piccolo quadrato grigio; da questo parte una freccia verso un cerchio azzurro. Quel cerchio e il terzo cerchio di sinistra sono collegati a un secondo quadrato grigio, da cui parte una freccia verso un altro cerchio. Quel cerchio e il quarto cerchio di sinistra sono collegati a un terzo quadrato grigio, che porta a un ultimo cerchio più grande, arancione, a destra. Stile da manuale tecnico, linee sottili, nessun testo.

**In impaginazione:** nei cerchi a = 3, b = −2, c = 8, f = −1, e = −6, d = 2, L = −2; nei quadrati ×, +, ×.

### Figura 5.2 — Lo stesso grafo percorso all'indietro

Nessun prompt: è una variante della Figura 5.1 in impaginazione. Sotto ogni cerchio, in un colore diverso, il suo gradiente (L: 1, d: −1, f: 2, e: −1, c: −1, a: 2, b: −3), e frecce tratteggiate che vanno da destra a sinistra.

## Capitolo 6 — La rete multilivello

### Figura 6.3 — La rete per lo XOR

> Diagramma su sfondo bianco, da sinistra a destra: due cerchi azzurri in colonna, poi tre cerchi verdi in colonna, poi un cerchio arancione. Ogni cerchio azzurro è collegato con una linea sottile a ciascun cerchio verde, e ogni cerchio verde è collegato al cerchio arancione. Dentro i cerchi verdi una piccola curva a forma di S. Stile da manuale tecnico, nessun testo.

**In impaginazione:** x₁, x₂ nei cerchi azzurri, «tanh» sotto i verdi, ŷ nel cerchio arancione.

### Figura 6.4 — Il modello di Bengio applicato ai caratteri

> Diagramma verticale su sfondo bianco, dal basso verso l'alto. In basso tre piccoli quadrati affiancati, ciascuno collegato con una freccia a una corta barra orizzontale di cinque cellette colorate (tre barre in tre colori tenui diversi). Le tre barre sono unite fianco a fianco in una barra lunga di quindici cellette. Sopra, un rettangolo con molti piccoli cerchi verdi in fila, collegati alla barra lunga da un fascio di linee sottili. In alto, un rettangolo più largo con molti piccoli cerchi arancioni, collegato al livello verde da un altro fascio di linee. Sopra ancora, un istogramma di barre sottili di altezze diverse. Stile da manuale tecnico, nessun testo.

**In impaginazione:** i caratteri «P», «i», «n» nei quadrati in basso; «C» accanto alle frecce; «tanh, 30» sul livello verde; «69 logit» su quello arancione; «softmax» sull'istogramma.

## Capitolo 9 — Dare memoria alla rete

### Figura 9.1 — Una RNN arrotolata e srotolata

> Clean technical illustration on white background: on the left a single rounded rectangle with an arrow coming from below, an arrow going up, and a curved arrow looping from its right side back into its left side; on the right five identical rounded rectangles in a horizontal row connected left to right by straight arrows, each with an arrow from below and an arrow going up; soft blue and grey flat vector style, no text, no letters, no labels.

**In impaginazione:** a sinistra «RNN» nel riquadro, xₜ in ingresso, zₜ in uscita, h sulla freccia curva; un segno di uguale; a destra gli ingressi P, i, n, o, c, le uscite i, n, o, c, c, le frecce h₁, h₂, h₃, h₄ e sotto la fila una graffa con «stessi pesi in ogni copia».

### Figura 9.2 — Dentro una cella LSTM

> Technical schematic on white background, a rounded rectangle cell; a thick horizontal line runs across the top from left to right with two small circular nodes on it; below, four small square boxes side by side, three in light blue and one in light orange, fed by two arrows entering from the bottom left; thin arrows connect the boxes to circular nodes on the top line and to a third circular node on the right that outputs an arrow to the right; clean flat vector style, muted blue and grey palette, no text, no letters, no symbols.

**In impaginazione:** cₜ₋₁ e cₜ agli estremi del nastro; «×» e «+» nei due nodi del nastro; hₜ₋₁ e xₜ in ingresso; σ, σ, σ e tanh nei quattro riquadri (f, i, o, g); «×» nel nodo finale e hₜ in uscita.

## Capitolo 13 — Il Transformer

### Figura 13.1 — Quattro teste

> Minimal flat vector illustration: a horizontal row of small square tiles at the bottom, above it four small magnifying lenses side by side in four different pastel colors, each lens sending thin curved arcs back toward different earlier tiles in the row, one to the immediately preceding tile, one a few tiles back, one far back; above the lenses four colored ribbons merging into a single grey rectangle; clean white background, no text, no letters, no numbers.

**In impaginazione:** nessuna etichetta obbligatoria; se serve, i caratteri di una parola di Pinocchio nelle tessere in basso.

### Figura 13.2 — Il blocco del Transformer

> Minimal flat vector diagram, vertical: a thick arrow rising from bottom to top as the main stream; two side branches leave the main arrow, the lower branch passes through a thin small box then a larger box containing four tiny lenses and rejoins the main arrow at a circle with a plus sign; the upper branch passes through a thin small box then a box with three horizontal stripes and rejoins at a second plus circle; soft pastel colors, white background, no text, no letters, no numbers.

**In impaginazione:** «LayerNorm» sui rettangoli sottili, «attenzione a più teste» e «feed-forward» sui due rettangoli grandi, «flusso residuo» lungo la freccia principale.

## Capitolo 18 — Dare i fatti al modello

### Figura 18.1 — Generazione aumentata dal recupero

> Minimal flat vector illustration, left to right: a small note card with a question mark, a bookshelf from which a hand pulls out three highlighted pages, then the three pages and the note card entering together a rounded box with a subtle neural network pattern, from which a speech bubble comes out; soft pastel colors, white background, no text, no letters, no numbers.

**In impaginazione:** nessuna etichetta obbligatoria; se serve, «domanda», «recupero», «modello linguistico», «risposta».
