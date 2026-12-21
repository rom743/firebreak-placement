"PMM0014111601"

import math
import os
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

# Carpeta de los datos: "data" junto a este fichero o, si no existe, la
# misma carpeta que este fichero.
CARPETA_SCRIPT = os.path.dirname(os.path.abspath(__file__))
CARPETA = os.path.join(CARPETA_SCRIPT, "data")
if not os.path.isdir(CARPETA):
    CARPETA = CARPETA_SCRIPT




def arista(i, j):
    """La arista {i, j} se escribe siempre como (menor, mayor), para que
    arista(0, 7) y arista(7, 0) sean la misma."""
    return (min(i, j), max(i, j))


def leer_grafo(nombre):
    """Devuelve: zonas (lista), E (lista de aristas) y V (V[i] = vecinas de i)."""
    fichero = os.path.join(CARPETA, "graph_" + nombre + "_probs.txt")
    V = {}
    for linea in open(fichero, encoding="utf-8"):
        if linea.strip() == "":
            continue
        i, j, _ = linea.split()          # la probabilidad no se usa
        i, j = int(i), int(j)
        V.setdefault(i, set()).add(j)
        V.setdefault(j, set()).add(i)
    zonas = sorted(V)
    E = sorted({arista(i, j) for i in V for j in V[i]})
    return zonas, E, V




def propagar(V, q, plan):
    quemadas = {q}
    cortadas = set()
    padre = {q: None}
    frente = [q]                         # zonas que acaban de arder
    t = 0
    while True:
        cortadas = cortadas | set(plan.get(t, []))     # cortes de la etapa t
        nuevas = []
        for i in frente:
            for j in sorted(V[i]):
                if j not in quemadas and arista(i, j) not in cortadas:
                    quemadas.add(j)
                    padre[j] = i
                    nuevas.append(j)
        if nuevas == []:                 # el fuego ya no avanza
            return quemadas, padre
        frente = nuevas
        t = t + 1


def limpiar_plan(V, q, plan):
    """Quita los cortes programados para despues de que el fuego se haya
    detenido: no cambian nada, solo ensucian la solucion."""
    quemadas, cortadas, t = {q}, set(), 0
    while True:
        cortadas = cortadas | set(plan.get(t, []))
        nuevas = {j for i in quemadas for j in V[i]
                  if j not in quemadas and arista(i, j) not in cortadas}
        if nuevas == set():
            return {s: plan[s] for s in plan if s <= t and plan[s] != []}
        quemadas = quemadas | nuevas
        t = t + 1


def camino_hasta(padre, j):
    """Reconstruye el camino q -> ... -> j que siguio el fuego."""
    camino = [j]
    while padre[camino[-1]] is not None:
        camino.append(padre[camino[-1]])
    camino.reverse()
    return tuple(camino)




def caminos_iniciales(V, q):
    quemadas, padre = propagar(V, q, {})
    caminos = set()
    for j in quemadas:
        if j != q:
            caminos.add(camino_hasta(padre, j))
    return caminos




def resolver_modelo(zonas, E, q, k, caminos, tiempo_max):
    # Etapas en las que puede hacer falta cortar: tantas como el camino mas largo.
    T = max(len(P) - 1 for P in caminos)

    # Numerar las variables
    indice = {}
    for e in E:
        for t in range(T):
            indice[("c", e, t)] = len(indice)
    for j in zonas:
        indice[("b", j)] = len(indice)
    nvar = len(indice)

    # Cada restriccion es (coeficientes, minimo, maximo), donde
    # coeficientes es una lista de pares (variable, numero).
    restricciones = []

    # (R1) b[q] = 1
    restricciones.append(([(("b", q), 1)], 1, 1))

    # (R2) c[e,t] - c[e,t-1] >= 0
    for e in E:
        for t in range(1, T):
            restricciones.append(([(("c", e, t), 1), (("c", e, t - 1), -1)], 0, np.inf))

    # (R3) cortes nuevos en cada etapa <= k
    restricciones.append(([(("c", e, 0), 1) for e in E], -np.inf, k))
    for t in range(1, T):
        coef = [(("c", e, t), 1) for e in E] + [(("c", e, t - 1), -1) for e in E]
        restricciones.append((coef, -np.inf, k))

    # (R4) una restriccion por cada camino conocido
    for P in caminos:
        j = P[-1]
        coef = [(("b", j), 1)]
        for s in range(1, len(P)):
            coef.append((("c", arista(P[s - 1], P[s]), s - 1), 1))
        restricciones.append((coef, 1, np.inf))

    # Pasar las restricciones a la matriz A
    filas, columnas, valores, lo, hi = [], [], [], [], []
    for f, (coef, minimo, maximo) in enumerate(restricciones):
        for variable, numero in coef:
            filas.append(f)
            columnas.append(indice[variable])
            valores.append(numero)
        lo.append(minimo)
        hi.append(maximo)
    A = coo_matrix((valores, (filas, columnas)), shape=(len(restricciones), nvar))

    # Objetivo: suma de las b[j]
    coste = np.zeros(nvar)
    for j in zonas:
        coste[indice[("b", j)]] = 1

    # Las c[e,t] son enteras (0 o 1); las b[j] pueden ser continuas en [0,1]
    entera = np.zeros(nvar)
    for e in E:
        for t in range(T):
            entera[indice[("c", e, t)]] = 1

    res = milp(c=coste, constraints=LinearConstraint(A, lo, hi), integrality=entera,
               bounds=Bounds(0, 1), options={"time_limit": tiempo_max, "disp": False})
    if res.x is None:
        return None, None, None

    # Traducir la solucion a un plan: la arista e se corta en la etapa t
    # si c[e,t] = 1 y c[e,t-1] = 0
    plan = {}
    for e in E:
        for t in range(T):
            ahora = res.x[indice[("c", e, t)]]
            antes = res.x[indice[("c", e, t - 1)]] if t > 0 else 0
            if ahora > 0.5 and antes < 0.5:
                plan.setdefault(t, []).append(e)
    b = {j: res.x[indice[("b", j)]] for j in zonas}

    # Cota inferior del optimo: el valor del modelo (si termino) o la cota
    # que da el resolvedor (si se paro por tiempo)
    if res.status == 0:
        cota = res.fun
    else:
        cota = res.mip_dual_bound
    return plan, b, (cota, res.status == 0)




def generacion_de_restricciones(zonas, E, V, q, k, tiempo_max=600, mostrar=False):
    caminos = caminos_iniciales(V, q)
    cota_inf = 1
    cota_sup = len(zonas)
    mejor_plan = {}
    inicio = time.time()
    iteracion = 0
    while True:
        iteracion = iteracion + 1
        restante = tiempo_max - (time.time() - inicio)
        if restante <= 0:
            break

        # a) resolver el modelo con los caminos conocidos
        plan, b, (cota, termino) = resolver_modelo(zonas, E, q, k, caminos, max(restante, 1))
        if plan is None:
            break
        cota_inf = max(cota_inf, math.ceil(cota - 1e-6))

        # b) incendio real con esos cortes
        quemadas, padre = propagar(V, q, plan)
        if len(quemadas) < cota_sup:
            cota_sup = len(quemadas)
            mejor_plan = plan

        if mostrar:
            print(f"   iteracion {iteracion:2d}: {len(caminos):4d} caminos | "
                  f"cota inferior {cota_inf:3d} | arden de verdad {len(quemadas):3d}")

        # c) caminos incumplidos
        nuevos = set()
        for j in quemadas:
            if b[j] < 0.5:
                nuevos.add(camino_hasta(padre, j))

        if nuevos == set():
            if termino:              # cumple TODAS las restricciones: optimo
                cota_inf = cota_sup
            break
        if cota_inf >= cota_sup:
            break
        caminos = caminos | nuevos

    mejor_plan = limpiar_plan(V, q, mejor_plan)
    return mejor_plan, cota_inf, cota_sup, iteracion, len(caminos), time.time() - inicio


# ---------------------------------------------------------------------
# PROGRAMA PRINCIPAL
# ---------------------------------------------------------------------

def texto_cortes(lista):
    return ", ".join("{" + str(a) + "," + str(b) + "}" for (a, b) in lista)


q = 1
k = 2

# Entregable: solucion exacta de graph_007
print("=== graph_007, q =", q, ", k =", k, "===")
zonas, E, V = leer_grafo("007")
plan, cinf, csup, it, ncam, tt = generacion_de_restricciones(zonas, E, V, q, k, mostrar=True)
quemadas, _ = propagar(V, q, plan)
print()
for t in sorted(plan):
    print("   etapa", t, ": cortar", texto_cortes(plan[t]))
print("   zonas quemadas:", sorted(quemadas))
print("   arden", len(quemadas), "| se salvan", len(zonas) - len(quemadas))
if cinf == csup:
    print("   solucion OPTIMA (cota inferior = cota superior =", csup, ")")
else:
    print("   el optimo esta entre", cinf, "y", csup)
print(f"   ({it} iteraciones, {ncam} caminos usados, {tt:.1f} s)")

# Comprobacion: el mismo metodo en los 6 grafos
print()
print("=== Los 6 grafos con el metodo exacto ===")
print("grafo       arden  salvadas  optimo?")
salvadas = []
for nombre in ["003", "004", "005", "007", "008", "010"]:
    zonas, E, V = leer_grafo(nombre)
    plan, cinf, csup, *_ = generacion_de_restricciones(zonas, E, V, q, k)
    quemadas, _ = propagar(V, q, plan)
    salvadas.append(len(zonas) - len(quemadas))
    print(f"graph_{nombre}   {len(quemadas):5d}  {len(zonas) - len(quemadas):8d}  "
          f"{'si' if cinf == csup else 'no'}")
print("media de zonas salvadas:", round(sum(salvadas) / len(salvadas), 3))
