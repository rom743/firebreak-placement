"PMM0014111601"

import os
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

# ----------------------------- parametros del experimento ------------
Q_INICIO = 1                # zona donde empieza el fuego
K = 1                       # cortafuegos por etapa
R_ESCENARIOS = 10           # escenarios para decidir cada etapa
S_SIMULACIONES = 200        # incendios simulados para medir el resultado
TIEMPO_POR_ETAPA = 3        # segundos maximos para planificar cada etapa
HORIZONTE = 100             # etapas que se planifican en cada decision (100 = todas)
SEMILLA = 20261004

CARPETA_SCRIPT = os.path.dirname(os.path.abspath(__file__))
CARPETA = os.path.join(CARPETA_SCRIPT, "data")
if not os.path.isdir(CARPETA):
    CARPETA = CARPETA_SCRIPT




def arista(i, j):
    """La arista {i, j} se escribe siempre como (menor, mayor)."""
    return (min(i, j), max(i, j))


def leer_grafo(nombre):
    """Devuelve zonas, E (aristas), V (V[i] = vecinas de i) y
    p (p[(i, j)] = probabilidad de que el fuego pase de i a j)."""
    fichero = os.path.join(CARPETA, "graph_" + nombre + "_probs.txt")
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
    vivos = set()
    for arco, prob in p.items():
        if rng.random() < prob:          # Bernoulli(p_ij)
            vivos.add(arco)
    return vivos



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
                        and (i, j) in vivos):                       # <- NUEVO
                    quemadas.add(j)
                    padre[j] = i
                    nuevas.append(j)
        if nuevas == []:
            return quemadas - set(Q), padre
        frente = nuevas
        t = t + 1


def camino_hasta(padre, j):
    """Camino u -> ... -> j que siguio el fuego (u es una zona del frente)."""
    camino = [j]
    while padre[camino[-1]] is not None:
        camino.append(padre[camino[-1]])
    camino.reverse()
    return tuple(camino)




def resolver_modelo(zonas, E, Q, C, k, caminos, R, H, tiempo_max):
    # caminos = conjunto de pares (w, camino)
    # Solo se deciden cortes en las H proximas etapas (0, ..., H-1). Si el
    # fuego cruza una arista mas tarde, cuenta como cortada si lo estaba al
    # final de la etapa H-1. Como se replanifica en cada etapa, no hace
    # falta planificar mas lejos, y el modelo es mucho mas pequeno.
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
    for e in libres:                                                    # (R2)
        for t in range(1, T):
            restricciones.append(([(("c", e, t), 1), (("c", e, t - 1), -1)], 0, np.inf))
    restricciones.append(([(("c", e, 0), 1) for e in libres], -np.inf, k))  # (R3)
    for t in range(1, T):
        coef = [(("c", e, t), 1) for e in libres] + [(("c", e, t - 1), -1) for e in libres]
        restricciones.append((coef, -np.inf, k))
    for (w, P) in caminos:                                              # (R4)
        coef = [(("b", w, P[-1]), 1)]
        for s in range(1, len(P)):
            etapa = min(s - 1, T - 1)            # despues de H-1, el corte "se congela"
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

    coste = np.zeros(nvar)                       # objetivo: la media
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

    # caminos iniciales: en cada escenario, los que seguiria el fuego sin mas cortes
    caminos = set()
    for w in range(R):
        nuevas, padre = propagar_desde(V, Q, frente, C, {}, escenarios[w])
        for j in nuevas:
            caminos.add((w, camino_hasta(padre, j)))
    if caminos == set():
        return {}                # en ningun escenario puede avanzar el fuego

    inicio = time.time()
    plan = {}
    while True:
        restante = tiempo_max - (time.time() - inicio)
        if restante <= 0:
            break
        nuevo_plan, b, termino = resolver_modelo(zonas, E, Q, C, k, caminos, R, H, max(restante, 1))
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
            break                # plan optimo para estos R escenarios
        caminos = caminos | incumplidos
    return plan




def horizonte_rodante(zonas, E, V, p, q, k, vivos_real, R, H, tiempo_por_etapa, rng,
                      memoria=None):
    # memoria: decisiones ya tomadas. La decision solo depende del ESTADO
    # (que ha ardido, cual es el frente y que esta cortado), asi que si en
    # otra simulacion ya se llego a este mismo estado, se reutiliza la
    # decision en vez de volver a calcularla. Muchas simulaciones pasan por
    # los mismos estados (la etapa 0, por ejemplo, es igual en todas).
    if memoria is None:
        memoria = {}
    Q = {q}
    frente = {q}
    C = set()
    plan_final = {}
    t = 0
    while True:
        estado = (frozenset(Q), frozenset(frente), frozenset(C))
        if estado not in memoria:
            plan = planificar(zonas, E, V, p, Q, frente, C, k, R, H, tiempo_por_etapa, rng)
            memoria[estado] = plan.get(0, [])
        cortes = memoria[estado]
        if cortes != []:
            plan_final[t] = cortes
        C = C | set(cortes)

        nuevas = set()
        for i in frente:
            for j in V[i]:
                if j not in Q and arista(i, j) not in C and (i, j) in vivos_real:
                    nuevas.add(j)
        if nuevas == set():
            return plan_final, Q
        Q = Q | nuevas
        frente = nuevas
        t = t + 1




def evaluar(nombre, q, k, R, H, S, tiempo_por_etapa, semilla, mostrar_cada=50):
    zonas, E, V, p = leer_grafo(nombre)
    rng_real = np.random.default_rng(semilla)          # monedas de los incendios reales
    rng_decision = np.random.default_rng(semilla + 1)  # escenarios para decidir
    salvadas = []
    memoria = {}                                       # decisiones por estado
    inicio = time.time()
    for sim in range(S):
        vivos_real = sortear_escenario(p, rng_real)
        nuevas, _ = propagar_desde(V, {q}, [q], set(), {}, vivos_real)   # sin ningun corte
        sin_bomberos = nuevas | {q}
        _, con_bomberos = horizonte_rodante(zonas, E, V, p, q, k, vivos_real, R, H,
                                            tiempo_por_etapa, rng_decision, memoria)
        salvadas.append(len(sin_bomberos) - len(con_bomberos))
        if mostrar_cada and (sim + 1) % mostrar_cada == 0:
            print(f"   {sim + 1} simulaciones: media de salvadas {np.mean(salvadas):.3f} "
                  f"({time.time() - inicio:.0f} s)", flush=True)
    salvadas = np.array(salvadas)
    media = salvadas.mean()
    error = 1.96 * salvadas.std(ddof=1) / np.sqrt(S)  # semiamplitud del IC al 95 %
    return media, error, time.time() - inicio




if __name__ == "__main__":
    print(f"q = {Q_INICIO}, k = {K}, R = {R_ESCENARIOS} escenarios por decision, "
          f"S = {S_SIMULACIONES} simulaciones, semilla {SEMILLA}")
    medias = []
    for nombre in ["003", "004", "005", "007", "008", "010"]:
        print(f"=== graph_{nombre}")
        media, error, tt = evaluar(nombre, Q_INICIO, K, R_ESCENARIOS, HORIZONTE, S_SIMULACIONES,
                                   TIEMPO_POR_ETAPA, SEMILLA)
        medias.append(media)
        print(f"   zonas salvadas: {media:.3f} +- {error:.3f}  (IC 95 %, {tt:.0f} s)")
    print(f"media en los 6 grafos: {np.mean(medias):.3f}")
