"""Red neuronal feed-forward para decidir movimiento.

La red recibe variables del entorno y devuelve probabilidades para:
izquierda, derecha, avanzar y retroceder.

Entradas usadas:
1. offset de línea central en rango [-1, 1]
2. valor absoluto del offset
3. línea detectada: 1 o 0
4. distancia normalizada al obstáculo
5. obstáculo cerca: 1 o 0
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np

from config import DISTANCIA_OBSTACULO_CM, DISTANCIA_MAXIMA_CM, RUTA_MODELO_RED


ACCIONES = ["izquierda", "derecha", "avanzar", "retroceder"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    x = np.array(x, dtype=float)
    x = x - np.max(x)
    exp = np.exp(x)
    return exp / np.sum(exp)


@dataclass
class ResultadoRed:
    accion: str
    salidas: dict[str, float]
    entradas: list[float]


class RedNeuronalMovimiento:
    def __init__(self, ruta_modelo: str = RUTA_MODELO_RED) -> None:
        self.ruta_modelo = ruta_modelo
        self.acciones = ACCIONES
        self.modelo_cargado = False
        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None
        self._cargar_modelo_si_existe()

    def _cargar_modelo_si_existe(self) -> None:
        if not os.path.exists(self.ruta_modelo):
            self._crear_modelo_inicial()
            return

        try:
            with open(self.ruta_modelo, "r", encoding="utf-8") as f:
                datos = json.load(f)
            self.W1 = np.array(datos["W1"], dtype=float)
            self.b1 = np.array(datos["b1"], dtype=float)
            self.W2 = np.array(datos["W2"], dtype=float)
            self.b2 = np.array(datos["b2"], dtype=float)
            self.acciones = datos.get("acciones", ACCIONES)
            self.modelo_cargado = True
        except Exception:
            self._crear_modelo_inicial()

    def _crear_modelo_inicial(self) -> None:
        """Modelo feed-forward inicial calibrado por reglas.

        No depende de TensorFlow. Es una red 5-6-4 con activación sigmoide.
        Puede reemplazarse por data/modelo_red_neuronal.json usando scripts/entrenar_red.py.
        """
        # x = [offset, abs_offset, linea, distancia_norm, obstaculo]
        self.W1 = np.array([
            [-12.0,  0.0,  2.0, 0.0,  0.0],   # neurona izquierda
            [ 12.0,  0.0,  2.0, 0.0,  0.0],   # neurona derecha
            [  0.0, -9.0,  4.0, 0.0, -4.0],   # neurona avanzar centrado
            [  0.0,  4.0,  1.0, 0.0,  0.0],   # curva fuerte
            [  0.0,  0.0, -6.0, 0.0,  2.0],   # línea perdida/obstáculo
            [  0.0,  0.0,  0.0, 3.0, -3.0],   # distancia segura
        ], dtype=float)

        self.b1 = np.array([-0.7, -0.7, 1.5, -1.2, -1.0, -0.5], dtype=float)

        # h -> [izquierda, derecha, avanzar, retroceder]
        self.W2 = np.array([
            [ 4.5, -2.0, -1.0,  1.2, -1.5, 0.0],
            [-2.0,  4.5, -1.0,  1.2, -1.5, 0.0],
            [-1.2, -1.2,  5.0, -0.8, -2.0, 1.0],
            [-1.0, -1.0, -2.0,  0.0,  5.0, -1.0],
        ], dtype=float)
        self.b2 = np.array([0.0, 0.0, 0.0, -0.8], dtype=float)
        self.modelo_cargado = False

    @staticmethod
    def _normalizar(offset: float | None, linea_detectada: bool, distancia_cm: float | None) -> list[float]:
        if offset is None:
            offset = 0.0
        offset = max(-1.0, min(1.0, float(offset)))
        abs_offset = abs(offset)
        linea = 1.0 if linea_detectada else 0.0

        if distancia_cm is None:
            distancia_norm = 1.0
            obstaculo = 0.0
        else:
            distancia_norm = max(0.0, min(1.0, float(distancia_cm) / DISTANCIA_MAXIMA_CM))
            obstaculo = 1.0 if distancia_cm <= DISTANCIA_OBSTACULO_CM else 0.0

        return [offset, abs_offset, linea, distancia_norm, obstaculo]

    def forward(self, entradas: list[float]) -> np.ndarray:
        x = np.array(entradas, dtype=float)
        h = sigmoid(self.W1 @ x + self.b1)
        y = self.W2 @ h + self.b2
        return softmax(y)

    def predecir(self, offset: float | None, linea_detectada: bool, distancia_cm: float | None) -> ResultadoRed:
        entradas = self._normalizar(offset, linea_detectada, distancia_cm)
        probs = self.forward(entradas)
        indice = int(np.argmax(probs))
        salidas = {accion: round(float(probs[i]), 3) for i, accion in enumerate(self.acciones)}
        return ResultadoRed(accion=self.acciones[indice], salidas=salidas, entradas=entradas)

    def guardar_modelo(self, ruta: str | None = None) -> None:
        ruta = ruta or self.ruta_modelo
        os.makedirs(os.path.dirname(ruta), exist_ok=True)
        datos = {
            "acciones": self.acciones,
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
        }
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(datos, f, indent=2)
