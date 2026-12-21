"PMM0014111601"

import os
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

TIEMPO_POR_ETAPA = 30        # segundos maximos para planificar cada etapa

CARPETA_SCRIPT = os.path.dirname(os.path.abspath(__file__))
CARPETA = os.path.join(CARPETA_SCRIPT, "data")
if not os.path.isdir(CARPETA):
    CARPETA = CARPETA_SCRIPT




def arista(i, j):
    """La arista {i, j} se escribe siempre como (menor, mayor)."""
    return (min(i, j), max(i, j))


def leer_grafo(nombre):
    """Devuelve: zonas (lista), E (lista de aristas) y V (V[i] = vecinas de i)."""
    fichero = os.path.join(CARPETA, "graph_" + nombre + "_probs.txt")
    V = {}
    for linea in open(fichero, encoding="utf-8"):
        if linea.strip() == "":
            continue
        i, j, _ = linea.split()
        i, j = int(i), int(j)
        V.setdefault(i, set()).add(j)
        V.setdefault(j, set()).add(i)
    zonas = sorted(V)
    E = sorted({arista(i, j) for i in V for j in V[i]})
    return zonas, E, V




def propagar_desde(V, Q, frente, C, plan):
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
                if j not in quemadas and arista(i, j) not in cortadas:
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




def resolver_modelo(zonas, E, Q, C, k, caminos, tiempo_max):
    T = max(len(P) - 1 for P in caminos)
    libres = [e for e in E if e not in C and not (e[0] in Q and e[1] in Q)]
    sin_quemar = [j for j in zonas if j not in Q]

    indice = {}
    for e in libres:
        for t in range(T):
            indice[("c", e, t)] = len(indice)
    for j in sin_quemar:
        indice[("b", j)] = len(indice)
    nvar = len(indice)

    restricciones = []
    for e in libres:                                            # (R2)
        for t in range(1, T):
            restricciones.append(([(("c", e, t), 1), (("c", e, t - 1), -1)], 0, np.inf))
    restricciones.append(([(("c", e, 0), 1) for e in libres], -np.inf, k))    # (R3)
    for t in range(1, T):
        coef = [(("c", e, t), 1) for e in libres] + [(("c", e, t - 1), -1) for e in libres]
        restricciones.append((coef, -np.inf, k))
    for P in caminos:                                           # (R4)
        coef = [(("b", P[-1]), 1)]
        for s in range(1, len(P)):
            coef.append((("c", arista(P[s - 1], P[s]), s - 1), 1))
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
    for j in sin_quemar:
        coste[indice[("b", j)]] = 1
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
    b = {j: res.x[indice[("b", j)]] for j in sin_quemar}
    return plan, b, res.status == 0




def planificar(zonas, E, V, Q, frente, C, k, tiempo_max):
    # caminos iniciales: los que seguiria el fuego si no se cortara nada mas
    nuevas, padre = propagar_desde(V, Q, frente, C, {})
    caminos = {camino_hasta(padre, j) for j in nuevas}
    if caminos == set():
        return {}, True                  # el fuego ya no puede avanzar

    inicio = time.time()
    plan = {}
    optimo = False
    while True:
        restante = tiempo_max - (time.time() - inicio)
        if restante <= 0:
            break
        nuevo_plan, b, termino = resolver_modelo(zonas, E, Q, C, k, caminos, max(restante, 1))
        if nuevo_plan is None:
            break
        plan = nuevo_plan
        nuevas, padre = propagar_desde(V, Q, frente, C, plan)
        incumplidos = {camino_hasta(padre, j) for j in nuevas if b[j] < 0.5}
        if incumplidos == set():
            optimo = termino             # plan optimo desde este estado
            break
        caminos = caminos | incumplidos
    return plan, optimo




def horizonte_rodante(zonas, E, V, q, k, tiempo_por_etapa=TIEMPO_POR_ETAPA):
    Q = {q}                  # zonas quemadas
    frente = {q}             # zonas que acaban de arder
    C = set()                # aristas cortadas
    plan_final = {}
    todas_optimas = True
    t = 0
    while True:
        # 1-2. planificar desde el estado real
        plan, optimo = planificar(zonas, E, V, Q, frente, C, k, tiempo_por_etapa)
        todas_optimas = todas_optimas and optimo

        # 3. aplicar solo los cortes de esta etapa
        cortes = plan.get(0, [])
        if cortes != []:
            plan_final[t] = cortes
        C = C | set(cortes)

        # 4. el fuego avanza una etapa
        nuevas = set()
        for i in frente:
            for j in V[i]:
                if j not in Q and arista(i, j) not in C:
                    nuevas.add(j)
        if nuevas == set():
            return plan_final, Q, todas_optimas
        Q = Q | nuevas
        frente = nuevas
        t = t + 1




def texto_cortes(lista):
    return ", ".join("{" + str(a) + "," + str(b) + "}" for (a, b) in lista)


q = 1
k = 2
salvadas = []
for nombre in ["003", "004", "005", "007", "008", "010"]:
    zonas, E, V = leer_grafo(nombre)
    inicio = time.time()
    plan, quemadas, todas_optimas = horizonte_rodante(zonas, E, V, q, k)
    salvadas.append(len(zonas) - len(quemadas))
    print(f"=== graph_{nombre}: arden {len(quemadas)}, se salvan {len(zonas) - len(quemadas)} "
          f"({time.time() - inicio:.1f} s)")
    for t in sorted(plan):
        print("   etapa", t, ": cortar", texto_cortes(plan[t]))
    if todas_optimas:
        print("   (todas las etapas se planificaron de forma optima: el resultado es optimo)")

print()
print("media de zonas salvadas en los 6 grafos:", round(sum(salvadas) / len(salvadas), 3))
