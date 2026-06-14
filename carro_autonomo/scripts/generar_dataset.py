"""Genera datos de entrenamiento y prueba para la red neuronal.

Columnas:
offset, abs_offset, linea_detectada, distancia_norm, obstaculo, accion
"""

import csv
import os
import random

random.seed(42)

ACCIONES = ["izquierda", "derecha", "avanzar", "retroceder"]


def accion_por_regla(offset, linea, obstaculo):
    if not linea or obstaculo:
        return "retroceder"
    if offset < -0.28:
        return "izquierda"
    if offset > 0.28:
        return "derecha"
    if offset < -0.08:
        return "izquierda"
    if offset > 0.08:
        return "derecha"
    return "avanzar"


def crear_filas(n):
    filas = []
    for _ in range(n):
        linea = 1 if random.random() > 0.08 else 0
        offset = random.uniform(-1, 1) if linea else 0.0
        distancia_cm = random.uniform(5, 180)
        distancia_norm = min(1.0, distancia_cm / 250.0)
        obstaculo = 1 if distancia_cm <= 22 else 0
        accion = accion_por_regla(offset, bool(linea), bool(obstaculo))
        filas.append([offset, abs(offset), linea, distancia_norm, obstaculo, accion])
    return filas


def guardar(ruta, filas):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["offset", "abs_offset", "linea_detectada", "distancia_norm", "obstaculo", "accion"])
        w.writerows(filas)


def main():
    base = os.path.join(os.path.dirname(__file__), "..", "data")
    guardar(os.path.join(base, "datos_entrenamiento.csv"), crear_filas(400))
    guardar(os.path.join(base, "datos_prueba.csv"), crear_filas(120))
    print("Dataset generado en data/")


if __name__ == "__main__":
    main()
