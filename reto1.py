"PMM0014111601"

import itertools   # para generar todas las combinaciones de k aristas




def leer_grafo(nombre_fichero):
    """Devuelve el diccionario p, con p[(i, j)] = p_ij."""
    p = {}
    for linea in open(nombre_fichero):
        if linea.strip() == "":          # saltar lineas vacias
            continue
        i, j, v = linea.split()
        p[(int(i), int(j))] = float(v)
    return p


def leer_inicio(nombre_fichero):
    """Devuelve el diccionario pi, con pi[l] = probabilidad de inicio en l."""
    pi = {}
    for linea in open(nombre_fichero):
        if linea.strip() == "":
            continue
        l, v = linea.split()
        pi[int(l)] = float(v)
    return pi




def arista(i, j):
    """La arista {i, j} se escribe siempre como (menor, mayor).
    Asi arista(0, 7) y arista(7, 0) son la misma: cortar una arista
    corta los dos sentidos."""
    return (min(i, j), max(i, j))


def lista_de_aristas(p):
    """El conjunto E de aristas, ordenado."""
    E = set()
    for (i, j) in p:
        E.add(arista(i, j))
    return sorted(E)


def calcular_vecinos(p, zonas):
    """V[i] = conjunto de vecinas de la zona i."""
    V = {}
    for i in zonas:
        V[i] = set()
    for (i, j) in p:
        V[i].add(j)
    return V



def caminos_cortos(p, V, l, j):
    caminos = []
    # camino directo  l -> j
    if (l, j) in p:
        caminos.append((p[(l, j)], [arista(l, j)]))
    # caminos de dos pasos  l -> i -> j
    for i in V[l] & V[j]:
        if i != l and i != j:
            a = p[(l, i)] * p[(i, j)]
            caminos.append((a, [arista(l, i), arista(i, j)]))
    return caminos


def preparar_caminos(p, zonas):
    """caminos[(l, j)] = lista de caminos cortos de l a j.
    Se calcula una sola vez y se reutiliza para todos los C."""
    V = calcular_vecinos(p, zonas)
    caminos = {}
    for l in zonas:
        for j in zonas:
            if j != l:
                caminos[(l, j)] = caminos_cortos(p, V, l, j)
    return caminos



def prob_no_arde(caminos_lj, C):
    prob = 1.0
    for (a, aristas_del_camino) in caminos_lj:
        cortado = False
        for e in aristas_del_camino:
            if e in C:
                cortado = True
        if not cortado:
            prob = prob * (1 - a)
    return prob


def F(zonas, caminos, pi, C):
    total = 0.0
    for l in zonas:
        esperadas = 1.0                      # la zona de inicio siempre arde
        for j in zonas:
            if j != l:
                esperadas = esperadas + (1 - prob_no_arde(caminos[(l, j)], C))
        total = total + pi[l] * esperadas
    return total


def busqueda_exhaustiva(zonas, caminos, pi, E, k):
    mejor_C = None
    mejor_F = float("inf")                   # "infinito" para empezar
    for C in itertools.combinations(E, k):
        valor = F(zonas, caminos, pi, set(C))
        if valor < mejor_F:
            mejor_F = valor
            mejor_C = C
    return mejor_C, mejor_F




k = 4
grafos = ["003", "004", "005", "007", "008", "010"]
pi = leer_inicio("inicio.txt")
zonas = sorted(pi)

lista_F0 = []
lista_F = []
for nombre in grafos:
    p = leer_grafo("graph_" + nombre + "_probs.txt")
    E = lista_de_aristas(p)
    caminos = preparar_caminos(p, zonas)

    F0 = F(zonas, caminos, pi, set())        # sin cortafuegos
    C_opt, F_opt = busqueda_exhaustiva(zonas, caminos, pi, E, k)

    lista_F0.append(F0)
    lista_F.append(F_opt)
    print("graph_" + nombre)
    print("   aristas cortadas :", C_opt)
    print("   F sin cortes     :", round(F0, 4))
    print("   F con cortes     :", round(F_opt, 4))
    print("   zonas salvadas   :", round(F0 - F_opt, 4))

print("Media de zonas quemadas sin cortes:", round(sum(lista_F0) / len(lista_F0), 4))
print("Media de zonas quemadas con cortes:", round(sum(lista_F) / len(lista_F), 4))
