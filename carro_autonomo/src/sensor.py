"""Lectura del sensor ultrasónico HC-SR04."""

from __future__ import annotations

import statistics
import time

from gpiozero import DistanceSensor

from config import DISTANCIA_MAXIMA_CM, ECHO, TRIG


class SensorUltrasonico:
    def __init__(self) -> None:
        # El HC-SR04 requiere divisor de voltaje en ECHO porque entrega 5V.
        self.sensor = DistanceSensor(
            echo=ECHO,
            trigger=TRIG,
            max_distance=DISTANCIA_MAXIMA_CM / 100.0,
            threshold_distance=0.2,
        )

    def distancia_cm(self, muestras: int = 3) -> float | None:
        lecturas: list[float] = []
        for _ in range(max(1, muestras)):
            try:
                valor = float(self.sensor.distance) * 100.0
                if 2.0 <= valor <= DISTANCIA_MAXIMA_CM:
                    lecturas.append(valor)
            except Exception:
                pass
            time.sleep(0.01)

        if not lecturas:
            return None
        return round(statistics.median(lecturas), 2)

    def cerrar(self) -> None:
        self.sensor.close()
