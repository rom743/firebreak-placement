"""Ilustracion para s > 2: MILP-SAA con s = 3 en graph_007, validado por Monte Carlo."""
import time, numpy as np
from reto1_rapido import Grafo, milp_saa, simular, nombre_aristas, SEED, DATA
import os
G = Grafo(os.path.join(DATA, "graph_007_probs.txt"), os.path.join(DATA, "inicio.txt"))
t0 = time.time()
C, F_saa, res = milp_saa(G, 4, 3, 100, np.random.default_rng(SEED))
print("s=3 corte:", nombre_aristas(G, C), "F_SAA =", round(F_saa, 4), f"({time.time()-t0:.1f} s)")
rng = np.random.default_rng(SEED + 1)   # muestra independiente para evaluar
print("MC fuera de muestra F(C) =", round(simular(G, C, 3, 200_000, rng), 4))
print("MC sin cortes F(vacio)  =", round(simular(G, [], 3, 200_000, np.random.default_rng(SEED + 1)), 4))
