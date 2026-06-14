"""Prueba independiente del HC-SR04."""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sensor import SensorUltrasonico

sensor = SensorUltrasonico()

try:
    while True:
        print("Distancia:", sensor.distancia_cm(), "cm")
        time.sleep(0.5)
except KeyboardInterrupt:
    sensor.cerrar()
