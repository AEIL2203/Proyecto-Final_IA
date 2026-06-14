"""Prueba específica del lado izquierdo del L298N."""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from motores import Motores

motores = Motores()
try:
    print("Solo lado izquierdo hacia adelante")
    motores._lado_izquierdo(0.65, adelante=True)
    motores._lado_derecho(0.0)
    time.sleep(3)

    print("Solo lado izquierdo hacia atrás")
    motores._lado_izquierdo(0.65, adelante=False)
    time.sleep(3)
finally:
    motores.cerrar()
