"PMM0014111601"

import os
import time
from collections import Counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

# ----------------------------- parametros del experimento ------------
K = 1                       # cortafuegos por etapa (condiciones del Reto 3)
R_ESCENARIOS = 10           # escenarios para decidir cada etapa
TIEMPO_POR_ETAPA = 3        # segundos maximos para planificar cada etapa
HORIZONTE = 100             # etapas que se planifican en cada decision
SEMILLA = 20261005

S_CRIBA = 2000              # fase 0: escenarios sin bomberos (baratos)
S_EVAL = 20                 # fase 1: incendios por candidata
S_CONF = 200                # fase 2: incendios por finalista
M_CANDIDATAS = 5            # zonas que pasan de la fase 0 a la 1
M_FINALISTAS = 2            # zonas que pasan de la fase 1 a la 2

GRAFOS = ["003", "004", "005", "007", "008", "010"]

CARPETA_SCRIPT = os.path.dirname(os.path.abspath(__file__))
CARPETA = os.path.join(CARPETA_SCRIPT, "data")
if not os.path.isdir(CARPETA):
    CARPETA = CARPETA_SCRIPT




def arista(i, j):
    return (min(i, j), max(i, j))


def leer_grafo(nombre):
    """zonas, E (aristas), V (vecinas) y p (probabilidades por arco)."""
    fichero = os.path.join(CARPETA, "graph_" + nombre + "_probs.txt")
    if not os.path.isfile(fichero):
        fichero = os.path.join(CARPETA, "graph_" + nombre + ".txt")
    V, p = {}, {}
    for linea in open(fichero, encoding="utf-8"):
        if linea.strip() == "":
            continue
        i, j, v = linea.split()
        i, j = int(i), int(j)
        p[(i, j)] = float(v)
        V.setdefault(i, set()).add(j)
        V.setdefault(j, set()).add(i)
    zonas = sorted(V)
    E = sorted({arista(i, j) for i in V for j in V[i]})
    return zonas, E, V, p


def sortear_escenario(p, rng):
    return {arco for arco, prob in p.items() if rng.random() < prob}


def propagar_desde(V, Q, frente, C, plan, vivos):
    quemadas = set(Q)
    cortadas = set(C)
    padre = {u: None for u in frente}
    frente = list(frente)
    t = 0
    while True:
        cortadas = cortadas | set(plan.get(t, []))
        nuevas = []
        for i in frente:
            for j in sorted(V[i]):
                if (j not in quemadas and arista(i, j) not in cortadas
                        and (i, j) in vivos):
                    quemadas.add(j)
                    padre[j] = i
                    nuevas.append(j)
        if nuevas == []:
            return quemadas - set(Q), padre
        frente = nuevas
        t = t + 1


def camino_hasta(padre, j):
    camino = [j]
    while padre[camino[-1]] is not None:
        camino.append(padre[camino[-1]])
    camino.reverse()
    return tuple(camino)


def resolver_modelo(zonas, E, Q, C, k, caminos, R, H, tiempo_max):
    T = min(H, max(len(P) - 1 for (w, P) in caminos))
    libres = [e for e in E if e not in C and not (e[0] in Q and e[1] in Q)]
    sin_quemar = [j for j in zonas if j not in Q]

    indice = {}
    for e in libres:
        for t in range(T):
            indice[("c", e, t)] = len(indice)
    for w in range(R):
        for j in sin_quemar:
            indice[("b", w, j)] = len(indice)
    nvar = len(indice)

    restricciones = []
    for e in libres:
        for t in range(1, T):
            restricciones.append(([(("c", e, t), 1), (("c", e, t - 1), -1)], 0, np.inf))
    restricciones.append(([(("c", e, 0), 1) for e in libres], -np.inf, k))
    for t in range(1, T):
        coef = [(("c", e, t), 1) for e in libres] + [(("c", e, t - 1), -1) for e in libres]
        restricciones.append((coef, -np.inf, k))
    for (w, P) in caminos:
        coef = [(("b", w, P[-1]), 1)]
        for s in range(1, len(P)):
            etapa = min(s - 1, T - 1)
            coef.append((("c", arista(P[s - 1], P[s]), etapa), 1))
        restricciones.append((coef, 1, np.inf))

    filas, columnas, valores, lo, hi = [], [], [], [], []
    for f, (coef, minimo, maximo) in enumerate(restricciones):
        for variable, numero in coef:
            filas.append(f)
            columnas.append(indice[variable])
            valores.append(numero)
        lo.append(minimo)
        hi.append(maximo)
    A = coo_matrix((valores, (filas, columnas)), shape=(len(restricciones), nvar))

    coste = np.zeros(nvar)
    for w in range(R):
        for j in sin_quemar:
            coste[indice[("b", w, j)]] = 1 / R
    entera = np.zeros(nvar)
    for e in libres:
        for t in range(T):
            entera[indice[("c", e, t)]] = 1

    res = milp(c=coste, constraints=LinearConstraint(A, lo, hi), integrality=entera,
               bounds=Bounds(0, 1), options={"time_limit": tiempo_max, "disp": False})
    if res.x is None:
        return None, None, False

    plan = {}
    for e in libres:
        for t in range(T):
            ahora = res.x[indice[("c", e, t)]]
            antes = res.x[indice[("c", e, t - 1)]] if t > 0 else 0
            if ahora > 0.5 and antes < 0.5:
                plan.setdefault(t, []).append(e)
    b = {(w, j): res.x[indice[("b", w, j)]] for w in range(R) for j in sin_quemar}
    return plan, b, res.status == 0


def planificar(zonas, E, V, p, Q, frente, C, k, R, H, tiempo_max, rng):
    escenarios = [sortear_escenario(p, rng) for w in range(R)]
    caminos = set()
    for w in range(R):
        nuevas, padre = propagar_desde(V, Q, frente, C, {}, escenarios[w])
        for j in nuevas:
            caminos.add((w, camino_hasta(padre, j)))
    if caminos == set():
        return {}

    inicio = time.time()
    plan = {}
    while True:
        restante = tiempo_max - (time.time() - inicio)
        if restante <= 0:
            break
        nuevo_plan, b, termino = resolver_modelo(zonas, E, Q, C, k, caminos, R, H,
                                                 max(restante, 1))
        if nuevo_plan is None:
            break
        plan = nuevo_plan
        incumplidos = set()
        for w in range(R):
            nuevas, padre = propagar_desde(V, Q, frente, C, plan, escenarios[w])
            for j in nuevas:
                if b[(w, j)] < 0.5:
                    incumplidos.add((w, camino_hasta(padre, j)))
        if incumplidos == set():
            break
        caminos = caminos | incumplidos
    return plan


def horizonte_rodante(zonas, E, V, p, q, k, vivos_real, R, H, tiempo_por_etapa, rng,
                      memoria=None, traza=None):
    """Devuelve las zonas quemadas. Si se pasa 'traza', se anota en ella la
    secuencia (etapa, frente, corte) de esta realizacion."""
    if memoria is None:
        memoria = {}
    Q, frente, C, t = {q}, {q}, set(), 0
    while True:
        estado = (frozenset(Q), frozenset(frente), frozenset(C))
        if estado not in memoria:
            memoria[estado] = planificar(zonas, E, V, p, Q, frente, C, k, R, H,
                                         tiempo_por_etapa, rng).get(0, [])
        cortes = memoria[estado]
        if traza is not None:
            traza.append((t, sorted(frente), list(cortes)))
        C = C | set(cortes)

        nuevas = {j for i in frente for j in V[i]
                  if j not in Q and arista(i, j) not in C and (i, j) in vivos_real}
        if nuevas == set():
            return Q
        Q, frente, t = Q | nuevas, nuevas, t + 1




def dano_sin_bomberos(V, p, zonas, semilla, S):
    """FASE 0. Zonas quemadas en media si los bomberos no actuaran.
    Es barato: solo propaga el fuego, sin resolver ningun modelo."""
    rng = np.random.default_rng(semilla)
    escenarios = [sortear_escenario(p, rng) for _ in range(S)]
    return {q: sum(len(propagar_desde(V, {q}, [q], set(), {}, v)[0]) + 1
                   for v in escenarios) / S
            for q in zonas}


def dano_con_bomberos(nombre, q, S, semilla=SEMILLA, guardar_traza=False):
    """FASES 1 y 2. Zonas quemadas en media con los bomberos actuando.
    Todas las zonas se comparan sobre los MISMOS S incendios, porque el
    generador se reinicia con la misma semilla en cada llamada."""
    zonas, E, V, p = leer_grafo(nombre)
    rng_real = np.random.default_rng(semilla)
    rng_decision = np.random.default_rng(semilla + 1)
    quemadas, memoria, trazas = [], {}, []
    for sim in range(S):
        vivos_real = sortear_escenario(p, rng_real)
        traza = [] if guardar_traza else None
        Q = horizonte_rodante(zonas, E, V, p, q, K, vivos_real, R_ESCENARIOS, HORIZONTE,
                              TIEMPO_POR_ETAPA, rng_decision, memoria, traza)
        quemadas.append(len(Q))
        if guardar_traza:
            trazas.append(traza)
    a = np.array(quemadas, dtype=float)
    error = 1.96 * a.std(ddof=1) / np.sqrt(S) if S > 1 else 0.0
    return a.mean(), error, memoria, trazas


def texto_cortes(cortes):
    return ", ".join("{" + str(i) + "," + str(j) + "}" for (i, j) in cortes) or "(ninguno)"


def describir_respuesta(q, memoria, trazas, etapas=3, mas_frecuentes=3):
    """Vuelca la respuesta dinamica de los bomberos: el corte de la etapa 0,
    las decisiones mas frecuentes de las etapas siguientes y una realizacion."""
    print(f"   RESPUESTA DE LOS BOMBEROS ANTE q = {q}")
    inicial = memoria.get((frozenset({q}), frozenset({q}), frozenset()), [])
    print(f"   etapa 0 (igual en todas las realizaciones): cortar {texto_cortes(inicial)}")

    for t in range(1, etapas):
        conteo = Counter()
        for traza in trazas:
            for (etapa, frente, cortes) in traza:
                if etapa == t:
                    conteo[(tuple(frente), tuple(cortes))] += 1
        if not conteo:
            continue
        print(f"   etapa {t}: decisiones mas frecuentes")
        for (frente, cortes), veces in conteo.most_common(mas_frecuentes):
            pct = 100 * veces / max(len(trazas), 1)
            print(f"      si arde {list(frente)} -> cortar {texto_cortes(cortes)}"
                  f"   ({pct:.0f} % de los incendios)")

    if trazas:
        print("   una realizacion completa (incendio n. 1):")
        for (etapa, frente, cortes) in trazas[0]:
            print(f"      etapa {etapa}: arde {frente} -> cortar {texto_cortes(cortes)}")




if __name__ == "__main__":
    print(f"RETO 4: k = {K}, R = {R_ESCENARIOS} escenarios por decision, semilla {SEMILLA}")
    print(f"criba {S_CRIBA} escenarios -> {M_CANDIDATAS} candidatas x {S_EVAL} incendios "
          f"-> {M_FINALISTAS} finalistas x {S_CONF} incendios\n")

    for nombre in GRAFOS:
        t0 = time.time()
        zonas, E, V, p = leer_grafo(nombre)
        print(f"=== graph_{nombre}")

        # FASE 0: criba
        sin = dano_sin_bomberos(V, p, zonas, SEMILLA, S_CRIBA)
        candidatas = sorted(zonas, key=lambda q: -sin[q])[:M_CANDIDATAS]
        print("   fase 0, peores zonas sin bomberos: "
              + ", ".join(f"{q} ({sin[q]:.2f})" for q in candidatas))

        # FASE 1: evaluacion
        evaluadas = []
        for q in candidatas:
            media, error, _, _ = dano_con_bomberos(nombre, q, S_EVAL)
            evaluadas.append((media, q))
            print(f"   fase 1, q = {q:2d}: {media:.2f} zonas quemadas")
        finalistas = [q for _, q in sorted(evaluadas, reverse=True)[:M_FINALISTAS]]

        # FASE 2: confirmacion
        mejor = None
        for q in finalistas:
            media, error, memoria, trazas = dano_con_bomberos(nombre, q, S_CONF,
                                                              guardar_traza=True)
            print(f"   fase 2, q = {q:2d}: {media:.3f} +- {error:.3f} zonas quemadas "
                  f"(IC 95 %, {S_CONF} incendios)")
            if mejor is None or media > mejor[0]:
                mejor = (media, error, q, memoria, trazas)

        media, error, q, memoria, trazas = mejor
        print(f"   -> ZONA ELEGIDA POR EL INCENDIARIO: q = {q}")
        print(f"   -> daño esperado: {media:.3f} +- {error:.3f} zonas quemadas "
              f"de {len(zonas)} (sin bomberos arderian {sin[q]:.2f})")
        describir_respuesta(q, memoria, trazas)
        print(f"   ({time.time() - t0:.0f} s)\n")
