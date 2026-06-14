"""Prueba de salidas de la red neuronal."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from red_neuronal_movimiento import RedNeuronalMovimiento

red = RedNeuronalMovimiento()

casos = [
    (-0.60, True, 100),
    (-0.20, True, 100),
    (0.00, True, 100),
    (0.25, True, 100),
    (0.70, True, 100),
    (None, False, 100),
    (0.0, True, 10),
]

for offset, linea, distancia in casos:
    r = red.predecir(offset, linea, distancia)
    print(f"offset={offset} linea={linea} distancia={distancia} -> {r.accion} {r.salidas}")
