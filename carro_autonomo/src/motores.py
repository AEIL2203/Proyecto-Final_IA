"""Control de motores 4WD con L298N usando gpiozero."""

from __future__ import annotations

import time
from dataclasses import dataclass

from gpiozero import DigitalOutputDevice, PWMOutputDevice

from config import (
    ENA,
    ENB,
    IN1,
    IN2,
    IN3,
    IN4,
    INVERTIR_MOTOR_DERECHO,
    INVERTIR_MOTOR_IZQUIERDO,
    VELOCIDAD_BASE,
    VELOCIDAD_CURVA_LENTA,
    VELOCIDAD_CURVA_RAPIDA,
    VELOCIDAD_GIRO,
    VELOCIDAD_MINIMA_MOTOR,
    VELOCIDAD_RETROCESO,
    GANANCIA_OFFSET,
    CORRECCION_MAXIMA,
)


@dataclass
class EstadoMotores:
    accion: str = "detenido"
    velocidad_izquierda: float = 0.0
    velocidad_derecha: float = 0.0


class Motores:
    """Maneja dos lados de motores mediante L298N.

    Esquema:
    - Lado izquierdo: ENA, IN1, IN2, OUT1/OUT2.
    - Lado derecho: ENB, IN3, IN4, OUT3/OUT4.
    """

    def __init__(self) -> None:
        self.in1 = DigitalOutputDevice(IN1)
        self.in2 = DigitalOutputDevice(IN2)
        self.in3 = DigitalOutputDevice(IN3)
        self.in4 = DigitalOutputDevice(IN4)
        self.ena = PWMOutputDevice(ENA, frequency=1000)
        self.enb = PWMOutputDevice(ENB, frequency=1000)
        self.estado = EstadoMotores()
        self.detener()

    @staticmethod
    def _limitar_velocidad(velocidad: float) -> float:
        velocidad = max(0.0, min(1.0, float(velocidad)))
        if 0.0 < velocidad < VELOCIDAD_MINIMA_MOTOR:
            return VELOCIDAD_MINIMA_MOTOR
        return velocidad

    def _lado_izquierdo(self, velocidad: float, adelante: bool = True) -> None:
        velocidad = self._limitar_velocidad(velocidad)
        if velocidad <= 0:
            self.in1.off()
            self.in2.off()
            self.ena.value = 0
            return

        sentido_adelante = adelante != INVERTIR_MOTOR_IZQUIERDO
        if sentido_adelante:
            self.in1.on()
            self.in2.off()
        else:
            self.in1.off()
            self.in2.on()
        self.ena.value = velocidad

    def _lado_derecho(self, velocidad: float, adelante: bool = True) -> None:
        velocidad = self._limitar_velocidad(velocidad)
        if velocidad <= 0:
            self.in3.off()
            self.in4.off()
            self.enb.value = 0
            return

        sentido_adelante = adelante != INVERTIR_MOTOR_DERECHO
        if sentido_adelante:
            self.in3.on()
            self.in4.off()
        else:
            self.in3.off()
            self.in4.on()
        self.enb.value = velocidad


    def _aplicar_lado_izquierdo_signed(self, velocidad: float) -> None:
        """Velocidad firmada: positiva avanza, negativa retrocede."""
        if velocidad >= 0:
            self._lado_izquierdo(abs(velocidad), adelante=True)
        else:
            self._lado_izquierdo(abs(velocidad), adelante=False)

    def _aplicar_lado_derecho_signed(self, velocidad: float) -> None:
        """Velocidad firmada: positiva avanza, negativa retrocede."""
        if velocidad >= 0:
            self._lado_derecho(abs(velocidad), adelante=True)
        else:
            self._lado_derecho(abs(velocidad), adelante=False)

    def conducir_diferencial(self, velocidad_izquierda: float, velocidad_derecha: float) -> None:
        """Control directo de cada lado del carro.

        Valores positivos avanzan y valores negativos retroceden.
        Esto permite tomar curvas más suaves que con acciones fijas.
        """
        velocidad_izquierda = max(-1.0, min(1.0, float(velocidad_izquierda)))
        velocidad_derecha = max(-1.0, min(1.0, float(velocidad_derecha)))

        self._aplicar_lado_izquierdo_signed(velocidad_izquierda)
        self._aplicar_lado_derecho_signed(velocidad_derecha)
        self.estado = EstadoMotores("diferencial", velocidad_izquierda, velocidad_derecha)

    def seguir_linea_por_offset(self, offset: float, velocidad_base: float = VELOCIDAD_BASE) -> None:
        """Sigue la línea central usando control proporcional.

        offset < 0: la línea está a la izquierda, por lo tanto se reduce el lado izquierdo
        y se aumenta el lado derecho para girar hacia la izquierda.

        offset > 0: la línea está a la derecha, por lo tanto se aumenta el lado izquierdo
        y se reduce el lado derecho para girar hacia la derecha.
        """
        if offset is None:
            self.detener()
            return

        offset = max(-1.0, min(1.0, float(offset)))
        correccion = max(-CORRECCION_MAXIMA, min(CORRECCION_MAXIMA, offset * GANANCIA_OFFSET))

        velocidad_izquierda = velocidad_base + correccion
        velocidad_derecha = velocidad_base - correccion

        # Si la curva es fuerte, permite que el lado interno se quede casi detenido.
        if abs(offset) >= 0.55:
            if offset > 0:
                velocidad_derecha = -VELOCIDAD_GIRO * 0.35
                velocidad_izquierda = VELOCIDAD_GIRO
            else:
                velocidad_izquierda = -VELOCIDAD_GIRO * 0.35
                velocidad_derecha = VELOCIDAD_GIRO

        self.conducir_diferencial(velocidad_izquierda, velocidad_derecha)

    def avanzar(self, velocidad: float = VELOCIDAD_BASE) -> None:
        self._lado_izquierdo(velocidad, adelante=True)
        self._lado_derecho(velocidad, adelante=True)
        self.estado = EstadoMotores("avanzar", velocidad, velocidad)

    def retroceder(self, velocidad: float = VELOCIDAD_RETROCESO) -> None:
        self._lado_izquierdo(velocidad, adelante=False)
        self._lado_derecho(velocidad, adelante=False)
        self.estado = EstadoMotores("retroceder", -velocidad, -velocidad)

    def derecha(self) -> None:
        """Curva derecha suave: lado izquierdo empuja más."""
        self._lado_izquierdo(VELOCIDAD_CURVA_RAPIDA, adelante=True)
        self._lado_derecho(VELOCIDAD_CURVA_LENTA, adelante=True)
        self.estado = EstadoMotores("derecha", VELOCIDAD_CURVA_RAPIDA, VELOCIDAD_CURVA_LENTA)

    def izquierda(self) -> None:
        """Curva izquierda suave: lado derecho empuja más."""
        self._lado_izquierdo(VELOCIDAD_CURVA_LENTA, adelante=True)
        self._lado_derecho(VELOCIDAD_CURVA_RAPIDA, adelante=True)
        self.estado = EstadoMotores("izquierda", VELOCIDAD_CURVA_LENTA, VELOCIDAD_CURVA_RAPIDA)

    def giro_derecha(self) -> None:
        """Giro fuerte hacia la derecha."""
        self._lado_izquierdo(VELOCIDAD_GIRO, adelante=True)
        self._lado_derecho(VELOCIDAD_GIRO * 0.7, adelante=False)
        self.estado = EstadoMotores("giro_derecha", VELOCIDAD_GIRO, -VELOCIDAD_GIRO * 0.7)

    def giro_izquierda(self) -> None:
        """Giro fuerte hacia la izquierda."""
        self._lado_izquierdo(VELOCIDAD_GIRO * 0.7, adelante=False)
        self._lado_derecho(VELOCIDAD_GIRO, adelante=True)
        self.estado = EstadoMotores("giro_izquierda", -VELOCIDAD_GIRO * 0.7, VELOCIDAD_GIRO)

    def detener(self) -> None:
        self.in1.off()
        self.in2.off()
        self.in3.off()
        self.in4.off()
        self.ena.value = 0
        self.enb.value = 0
        self.estado = EstadoMotores("detenido", 0.0, 0.0)

    def ejecutar_accion(self, accion: str) -> None:
        accion = (accion or "detener").lower().strip()
        if accion == "avanzar":
            self.avanzar()
        elif accion == "izquierda":
            self.izquierda()
        elif accion == "derecha":
            self.derecha()
        elif accion == "giro_izquierda":
            self.giro_izquierda()
        elif accion == "giro_derecha":
            self.giro_derecha()
        elif accion == "retroceder":
            self.retroceder()
        else:
            self.detener()

    def pulso_arranque(self, duracion: float = 0.12) -> None:
        """Pequeño impulso para vencer fricción inicial si el carro está pesado."""
        self.avanzar(max(VELOCIDAD_BASE, 0.45))
        time.sleep(duracion)

    def cerrar(self) -> None:
        self.detener()
        for dispositivo in (self.in1, self.in2, self.in3, self.in4, self.ena, self.enb):
            dispositivo.close()
