"""Prueba independiente de motores L298N.
Ejecutar con el carrito levantado.
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from motores import Motores


motores = Motores()

try:
    pruebas = [
        ("avanzar", motores.avanzar, 2),
        ("detener", motores.detener, 1),
        ("retroceder", motores.retroceder, 2),
        ("detener", motores.detener, 1),
        ("izquierda", motores.izquierda, 2),
        ("detener", motores.detener, 1),
        ("derecha", motores.derecha, 2),
        ("detener", motores.detener, 1),
        ("giro_izquierda", motores.giro_izquierda, 2),
        ("detener", motores.detener, 1),
        ("giro_derecha", motores.giro_derecha, 2),
    ]

    for nombre, funcion, segundos in pruebas:
        print(f"Prueba: {nombre}")
        funcion()
        time.sleep(segundos)

finally:
    print("Deteniendo motores")
    motores.cerrar()
