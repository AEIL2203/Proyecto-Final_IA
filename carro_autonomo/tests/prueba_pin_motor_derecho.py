"""Prueba específica del lado derecho del L298N."""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from motores import Motores

motores = Motores()
try:
    print("Solo lado derecho hacia adelante")
    motores._lado_izquierdo(0.0)
    motores._lado_derecho(0.65, adelante=True)
    time.sleep(3)

    print("Solo lado derecho hacia atrás")
    motores._lado_derecho(0.65, adelante=False)
    time.sleep(3)
finally:
    motores.cerrar()
