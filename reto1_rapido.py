"PMM0014111601"

"""
Reto 1 - "Mas vale prevenir..."  (Lo que arde)

Elegir k cortafuegos (aristas) que minimicen el numero esperado de zonas
quemadas en s etapas, con zona de inicio aleatoria (pi) y propagacion por
cascada independiente (p_ij).

Metodos implementados:
  1. F_exacta(C): evaluacion EXACTA de E|Q_s^C| para s = 2 (formula cerrada
     por caminos de longitud <= 2, que son independientes entre si).
  2. exhaustiva(): optimo global certificado recorriendo todos los C(m,k)
     subconjuntos (vectorizado con mascaras de bits).
  3. greedy_local(): heuristica escalable (greedy + busqueda local por
     intercambios), evaluada con la formula exacta.
  4. milp_saa(): Sample Average Approximation + MILP. Valido para CUALQUIER s;
     es el metodo propuesto para s > 2.
  5. simular(): Monte Carlo del proceso literal (sin usar el lema de arcos
     vivos) para validar la formula exacta.

Uso:  python3 reto1.py            (resuelve los 6 grafos con k=4, s=2)
Requisitos: Python 3.10+, numpy, scipy (>= 1.9, para scipy.optimize.milp).
"""
import glob
import itertools
import os
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

SEED = 20261003
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


# ----------------------------------------------------------------- datos
class Grafo:
    def __init__(self, fichero, fichero_inicio):
        self.nombre = os.path.basename(fichero).replace("_probs.txt", "")
        self.p = {}
        for linea in open(fichero):
            if linea.strip():
                i, j, v = linea.split()
                self.p[(int(i), int(j))] = float(v)
        self.pi = {}
        for linea in open(fichero_inicio):
            if linea.strip():
                l, v = linea.split()
                self.pi[int(l)] = float(v)
        self.N = sorted(set(self.pi) | {a for arco in self.p for a in arco})
        # simetria de A (hipotesis del enunciado)
        assert all((j, i) in self.p for (i, j) in self.p), "A no es simetrico"
        self.E = sorted({tuple(sorted(a)) for a in self.p})   # aristas {i,j}, i<j
        self.idx = {e: k for k, e in enumerate(self.E)}       # arista -> indice
        self.vec = {i: set() for i in self.N}
        for (i, j) in self.p:
            self.vec[i].add(j)

    def arista(self, i, j):
        return self.idx[(min(i, j), max(i, j))]


# --------------------------------------------- formula exacta para s = 2
def caminos_s2(G):
    """Lista de caminos de longitud <= 2 desde cada l a cada j != l.

    Devuelve arrays (grupo, prob, mascara, peso_grupo):
      grupo[c]   indice del par (l, j) al que pertenece el camino c
      prob[c]    probabilidad de que el camino este vivo
      mascara[c] bits de las aristas que usa (cortar una lo bloquea)
      peso[g]    pi_l del par g
    Los caminos de un mismo par no comparten arcos -> independientes.
    """
    grupo, prob, masc, peso = [], [], [], []
    g = 0
    for l in G.N:
        for j in G.N:
            if j == l:
                continue
            hay = False
            if (l, j) in G.p:
                grupo.append(g); prob.append(G.p[(l, j)])
                masc.append(1 << G.arista(l, j)); hay = True
            for i in G.vec[l] & G.vec[j]:
                if i in (l, j):
                    continue
                grupo.append(g); prob.append(G.p[(l, i)] * G.p[(i, j)])
                masc.append((1 << G.arista(l, i)) | (1 << G.arista(i, j)))
                hay = True
            if hay:
                peso.append(G.pi[l]); g += 1
    return (np.array(grupo), np.array(prob),
            np.array(masc, dtype=np.uint64), np.array(peso))


class EvaluadorS2:
    """F(C) = E|Q_2^C| exacta. Admite evaluar muchos C a la vez."""

    def __init__(self, G):
        self.G = G
        g, a, m, w = caminos_s2(G)
        orden = np.argsort(g, kind="stable")
        self.g, self.m = g[orden], m[orden]
        self.loga = np.log1p(-a[orden])          # log(1 - a_c)
        self.w = w
        self.inicios = np.searchsorted(self.g, np.arange(len(w)))
        self.base = sum(G.pi[l] for l in G.N)    # la zona de inicio (=1)

    def F_lote(self, mascaras_C):
        """mascaras_C: array uint64 de conjuntos de corte. Devuelve F(C)."""
        C = np.asarray(mascaras_C, dtype=np.uint64)[:, None]
        vivo = (self.m[None, :] & C) == 0                     # camino no cortado
        lq = np.add.reduceat(vivo * self.loga[None, :], self.inicios, axis=1)
        p_arde = 1.0 - np.exp(lq)                             # P_l(j in Q_2)
        return self.base + p_arde @ self.w

    def F(self, C_aristas):
        mask = 0
        for e in C_aristas:
            mask |= 1 << e
        return float(self.F_lote([mask])[0])


# ------------------------------------------- 1) busqueda exhaustiva
def exhaustiva(ev, k, lote=20000):
    m = len(ev.G.E)
    bits = np.array([1 << e for e in range(m)], dtype=np.uint64)
    mejor_F, mejor_C = np.inf, None
    combos = itertools.combinations(range(m), k)
    while True:
        bloque = np.array(list(itertools.islice(combos, lote)), dtype=np.int64)
        if len(bloque) == 0:
            break
        masks = np.bitwise_or.reduce(bits[bloque], axis=1)
        Fs = ev.F_lote(masks)
        t = int(np.argmin(Fs))
        if Fs[t] < mejor_F - 1e-12:
            mejor_F, mejor_C = float(Fs[t]), tuple(int(e) for e in bloque[t])
    return mejor_C, mejor_F


# --------------------------------- 2) greedy + busqueda local (escalable)
def greedy_local(ev, k):
    m = len(ev.G.E)
    bits = np.array([1 << e for e in range(m)], dtype=np.uint64)
    C = []
    for _ in range(k):                                   # greedy
        mask = int(np.bitwise_or.reduce(bits[C])) if C else 0
        cand = [e for e in range(m) if e not in C]
        Fs = ev.F_lote(np.array([mask | (1 << e) for e in cand], dtype=np.uint64))
        C.append(cand[int(np.argmin(Fs))])
    F_greedy, C_greedy = ev.F(C), list(C)
    mejora = True
    while mejora:                                        # intercambios 1-1
        mejora = False
        actual = ev.F(C)
        vecinos = [(a, b) for a in C for b in range(m) if b not in C]
        masks = []
        for a, b in vecinos:
            D = [e for e in C if e != a] + [b]
            masks.append(int(np.bitwise_or.reduce(bits[D])))
        Fs = ev.F_lote(np.array(masks, dtype=np.uint64))
        t = int(np.argmin(Fs))
        if Fs[t] < actual - 1e-12:
            a, b = vecinos[t]
            C = [e for e in C if e != a] + [b]
            mejora = True
    return tuple(sorted(C_greedy)), F_greedy, tuple(sorted(C)), ev.F(C)


# ------------------------------- 3) simulacion del proceso literal
def simular(G, C_aristas, s, R, rng):
    """Monte Carlo de E|Q_s^C| simulando la dinamica etapa a etapa."""
    cortadas = {G.E[e] for e in C_aristas}
    nodos = np.array(G.N)
    probs = np.array([G.pi[l] for l in G.N])
    total = 0
    for _ in range(R):
        q = int(rng.choice(nodos, p=probs))
        quemadas, frente = {q}, [q]
        for _t in range(s):
            nuevo = []
            for i in frente:
                for j in G.vec[i]:
                    if j in quemadas or (min(i, j), max(i, j)) in cortadas:
                        continue
                    if rng.random() < G.p[(i, j)]:
                        quemadas.add(j); nuevo.append(j)
            frente = nuevo
            if not frente:
                break
        total += len(quemadas)
    return total / R


# -------------------------------- 4) SAA + MILP (cualquier s)
def milp_saa(G, k, s, R_por_inicio, rng, tiempo_max=300):
    """min (1/R) sum_w sum_j b_{j,s}^w  s.a.
         b_{q_w,0}^w = 1
         b_{j,t}^w >= b_{j,t-1}^w
         b_{j,t}^w >= b_{i,t-1}^w - x_{ij}     para cada arco VIVO (i,j) en w
         sum_e x_e = k,  x binaria,  b en [0,1]
    Muestreo estratificado por zona de inicio: R_por_inicio escenarios para
    cada l, con peso pi_l / R_por_inicio. Solo se crean variables para las
    zonas alcanzables en <= s pasos en el grafo vivo SIN cortes (el resto
    no puede arder)."""
    m = len(G.E)
    nvar = m
    filas, cols, vals, lb, ub = [], [], [], [], []
    coste = [0.0] * m
    fila = 0
    for l in G.N:
        if G.pi[l] == 0:
            continue
        w_esc = G.pi[l] / R_por_inicio
        for _ in range(R_por_inicio):
            vivos = {a for a, v in G.p.items() if rng.random() < v}
            # BFS en el grafo vivo hasta profundidad s
            dist, frente = {l: 0}, [l]
            for t in range(1, s + 1):
                nf = []
                for i in frente:
                    for j in G.vec[i]:
                        if (i, j) in vivos and j not in dist:
                            dist[j] = t; nf.append(j)
                frente = nf
            # variables b_{j,t} para j alcanzable y dist[j] <= t <= s
            var = {}
            for j, dj in dist.items():
                for t in range(dj, s + 1):
                    var[(j, t)] = nvar; nvar += 1
                    coste.append(w_esc if t == s else 0.0)
            # b_{l,0} = 1  -> lo imponemos via cota inferior abajo
            fijo = var[(l, 0)]
            for (j, t), v in var.items():
                if t == 0:
                    continue
                if (j, t - 1) in var:                      # monotonia
                    filas += [fila, fila]; cols += [v, var[(j, t - 1)]]
                    vals += [1, -1]; lb.append(0); ub.append(np.inf); fila += 1
                for i in G.vec[j]:                          # propagacion
                    if (i, j) in vivos and (i, t - 1) in var:
                        e = G.arista(i, j)
                        filas += [fila, fila, fila]
                        cols += [v, var[(i, t - 1)], e]
                        vals += [1, -1, 1]
                        lb.append(0); ub.append(np.inf); fila += 1
            filas.append(fila); cols.append(fijo); vals.append(1)
            lb.append(1); ub.append(1); fila += 1
    # sum x = k
    filas += [fila] * m; cols += list(range(m)); vals += [1] * m
    lb.append(k); ub.append(k); fila += 1
    A = coo_matrix((vals, (filas, cols)), shape=(fila, nvar)).tocsr()
    integr = np.zeros(nvar); integr[:m] = 1
    res = milp(c=np.array(coste), constraints=LinearConstraint(A, lb, ub),
               integrality=integr, bounds=Bounds(0, 1),
               options={"time_limit": tiempo_max, "disp": False})
    x = res.x[:m]
    C = tuple(int(e) for e in np.where(x > 0.5)[0])
    return C, float(res.fun), res      # res.fun = estimacion SAA de F(C)


# ------------------------------------------------------------- main
def nombre_aristas(G, C):
    return ", ".join(f"{{{G.E[e][0]},{G.E[e][1]}}}" for e in sorted(C))


def main(k=4, s=2, R_sim=200_000, R_saa=150):
    ficheros = sorted(glob.glob(os.path.join(DATA, "graph_*_probs.txt")))
    inicio = os.path.join(DATA, "inicio.txt")
    filas = []
    for f in ficheros:
        G = Grafo(f, inicio)
        ev = EvaluadorS2(G)
        t0 = time.time()
        F0 = ev.F([])
        C_opt, F_opt = exhaustiva(ev, k)
        t_exh = time.time() - t0
        Cg, Fg, Cl, Fl = greedy_local(ev, k)
        rng = np.random.default_rng(SEED)
        F_mc = simular(G, C_opt, s, R_sim, rng)
        rng = np.random.default_rng(SEED)
        t0 = time.time()
        C_saa, _, _ = milp_saa(G, k, s, R_saa, rng)
        t_saa = time.time() - t0
        F_saa = ev.F(C_saa)
        filas.append(dict(G=G.nombre, m=len(G.E), F0=F0, C=nombre_aristas(G, C_opt),
                          F=F_opt, S=F0 - F_opt, F_mc=F_mc, t_exh=t_exh,
                          Fg=Fg, Fl=Fl, Cg=nombre_aristas(G, Cg),
                          F_saa=F_saa, t_saa=t_saa, C_saa=nombre_aristas(G, C_saa)))
        r = filas[-1]
        print(f"\n== {r['G']}  (m = {r['m']} aristas, C(m,{k}) combinaciones)")
        print(f"  F(vacio)            = {r['F0']:.4f}")
        print(f"  Optimo exhaustivo   : {r['C']}")
        print(f"  F(C*)               = {r['F']:.4f}   (exhaustiva en {r['t_exh']:.1f} s)")
        print(f"  Zonas salvadas S    = {r['S']:.4f}")
        print(f"  Monte Carlo F(C*)   = {r['F_mc']:.4f}   (R = {R_sim}, semilla {SEED})")
        print(f"  Greedy              : {r['Cg']}  F = {r['Fg']:.4f}")
        print(f"  Greedy + local      : F = {r['Fl']:.4f}")
        print(f"  MILP-SAA ({R_saa}/inicio): {r['C_saa']}  F exacta = {r['F_saa']:.4f}  ({r['t_saa']:.1f} s)")
    print("\n== Resumen")
    print(f"{'grafo':10s} {'F(vacio)':>9s} {'F(C*)':>8s} {'salvadas':>9s} {'greedy':>8s} {'g+local':>8s} {'MILP-SAA':>9s}  aristas cortadas")
    for r in filas:
        print(f"{r['G']:10s} {r['F0']:9.4f} {r['F']:8.4f} {r['S']:9.4f} {r['Fg']:8.4f} {r['Fl']:8.4f} {r['F_saa']:9.4f}  {r['C']}")
    print(f"{'media':10s} {np.mean([r['F0'] for r in filas]):9.4f} "
          f"{np.mean([r['F'] for r in filas]):8.4f} {np.mean([r['S'] for r in filas]):9.4f}")
    return filas


if __name__ == "__main__":
    main()
