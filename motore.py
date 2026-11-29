import math

class Valore:
    def __init__(self, dato, figli=(), op=""):
        self.dato = dato
        self.grad = 0.0
        self._indietro = lambda: None
        self._figli = set(figli)
        self._op = op

    def __repr__(self):
        return f"Valore(dato={self.dato:.4f}, grad={self.grad:.4f})"

    def __add__(self, altro):
        altro = altro if isinstance(altro, Valore) else Valore(altro)
        out = Valore(self.dato + altro.dato, (self, altro), "+")
        def _indietro():
            self.grad += out.grad
            altro.grad += out.grad
        out._indietro = _indietro
        return out

    def __mul__(self, altro):
        altro = altro if isinstance(altro, Valore) else Valore(altro)
        out = Valore(self.dato * altro.dato, (self, altro), "*")
        def _indietro():
            self.grad += altro.dato * out.grad
            altro.grad += self.dato * out.grad
        out._indietro = _indietro
        return out

    def __pow__(self, k):
        out = Valore(self.dato ** k, (self,), f"**{k}")
        def _indietro():
            self.grad += k * self.dato ** (k - 1) * out.grad
        out._indietro = _indietro
        return out

    def exp(self):
        out = Valore(math.exp(self.dato), (self,), "exp")
        def _indietro():
            self.grad += out.dato * out.grad
        out._indietro = _indietro
        return out

    def log(self):
        out = Valore(math.log(self.dato), (self,), "log")
        def _indietro():
            self.grad += (1 / self.dato) * out.grad
        out._indietro = _indietro
        return out

    def tanh(self):
        t = math.tanh(self.dato)
        out = Valore(t, (self,), "tanh")
        def _indietro():
            self.grad += (1 - t ** 2) * out.grad
        out._indietro = _indietro
        return out

    def relu(self):
        out = Valore(self.dato if self.dato > 0 else 0.0, (self,), "relu")
        def _indietro():
            self.grad += (1.0 if self.dato > 0 else 0.0) * out.grad
        out._indietro = _indietro
        return out

    def sigmoide(self):
        s = 1 / (1 + math.exp(-self.dato))
        out = Valore(s, (self,), "sigmoide")
        def _indietro():
            self.grad += s * (1 - s) * out.grad
        out._indietro = _indietro
        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, altro):
        return self + (-altro)

    def __truediv__(self, altro):
        return self * altro ** -1

    def __radd__(self, altro):
        return self + altro

    def __rmul__(self, altro):
        return self * altro

    def __rsub__(self, altro):
        return (-self) + altro

    def indietro(self):
        ordine, visti = [], set()
        pila = [(self, False)]
        while pila:
            v, figli_fatti = pila.pop()
            if figli_fatti:
                ordine.append(v)
            elif v not in visti:
                visti.add(v)
                pila.append((v, True))
                for figlio in v._figli:
                    pila.append((figlio, False))
        self.grad = 1.0
        for v in reversed(ordine):
            v._indietro()
