"""Programa principal del carro autónomo.

Cumple con:
- Avanzar por carretera marcada en el suelo.
- Seguir línea blanca central usando cámara.
- Enviar video por WiFi mediante Flask.
- Detenerse con semáforo rojo/amarillo o STOP.
- Detenerse ante obstáculo y continuar cuando se retire.
- Usar red neuronal feed-forward para movimiento.

Ejemplos:
    python3 src/main_autonomo.py --solo-video
    python3 src/main_autonomo.py
    python3 src/main_autonomo.py --modo-offset
    python3 src/main_autonomo.py --ignorar-semaforo --ignorar-stop
"""

from __future__ import annotations

import argparse
import time

from config import (
    AMARILLO_DETIENE,
    DISTANCIA_LIBRE_CM,
    DISTANCIA_OBSTACULO_CM,
    OFFSET_CURVA_FUERTE,
    OFFSET_CURVA_SUAVE,
    PAUSA_CONTROL,
    TIEMPO_BUSQUEDA_LINEA,
    USAR_OBSTACULO,
    USAR_RED_NEURONAL,
    USAR_SEMAFORO,
    USAR_STOP,
    USAR_SENALES_TRANSITO,
    SENAL_PRECAUCION_REDUCE_VELOCIDAD,
    VELOCIDAD_PRECAUCION,
)
from motores import Motores
from red_neuronal_movimiento import RedNeuronalMovimiento
from sensor import SensorUltrasonico
from servidor_video import iniciar_servidor_video


def accion_por_offset(offset: float | None) -> str:
    if offset is None:
        return "detener"

    if offset <= -OFFSET_CURVA_FUERTE:
        return "giro_izquierda"
    if offset < -OFFSET_CURVA_SUAVE:
        return "izquierda"
    if offset >= OFFSET_CURVA_FUERTE:
        return "giro_derecha"
    if offset > OFFSET_CURVA_SUAVE:
        return "derecha"
    return "avanzar"


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Carro autónomo Raspberry Pi 5")
    parser.add_argument("--solo-video", action="store_true", help="Solo inicia cámara y servidor Flask; no mueve motores.")
    parser.add_argument("--sin-motores", action="store_true", help="Ejecuta decisiones pero no manda señales al L298N.")
    parser.add_argument("--modo-offset", action="store_true", help="Usa control por offset en lugar de red neuronal para calibrar pista.")
    parser.add_argument("--usar-red", action="store_true", help="Fuerza el uso de la red neuronal para mover el carro.")
    parser.add_argument("--ignorar-semaforo", action="store_true", help="Lee semáforo pero no lo usa para detener.")
    parser.add_argument("--ignorar-stop", action="store_true", help="Lee STOP pero no lo usa para detener.")
    parser.add_argument("--ignorar-obstaculo", action="store_true", help="Ignora el HC-SR04 para pruebas.")
    parser.add_argument("--ignorar-senales", action="store_true", help="Lee señales de tránsito básicas pero no las usa para detener/reducir velocidad.")
    return parser


def main() -> None:
    args = crear_parser().parse_args()

    print("==============================================")
    print("Carro autónomo con Raspberry Pi 5")
    print("Cámara + Flask + HC-SR04 + L298N + Red neuronal")
    print("Versión completa sin servo")
    print("==============================================")

    camara = None
    motores = None
    sensor = None

    ultima_linea_tiempo = 0.0
    ultimo_offset = 0.0
    obstaculo_bloqueado = False

    usar_semaforo = USAR_SEMAFORO and not args.ignorar_semaforo
    usar_stop = USAR_STOP and not args.ignorar_stop
    usar_obstaculo = USAR_OBSTACULO and not args.ignorar_obstaculo
    usar_senales = USAR_SENALES_TRANSITO and not args.ignorar_senales
    usar_red = (USAR_RED_NEURONAL or args.usar_red) and not args.modo_offset

    try:
        camara = iniciar_servidor_video()

        if args.solo_video:
            print("[MODO] Solo video. Abre http://IP_DE_LA_RASPBERRY:5000")
            print("Presiona CTRL+C para salir.")
            while True:
                time.sleep(1)

        if not args.sin_motores:
            motores = Motores()
        else:
            print("[MODO] Sin motores: se imprimen acciones pero no se mueve el L298N.")

        if usar_obstaculo:
            sensor = SensorUltrasonico()
        else:
            print("[MODO] Obstáculo ignorado.")

        red = RedNeuronalMovimiento()

        print("[CONTROL] Iniciando navegación autónoma...")
        print(f"[CONTROL] Semáforo activo: {usar_semaforo} | STOP activo: {usar_stop} | Señales activo: {usar_senales} | Obstáculo activo: {usar_obstaculo}")
        print(f"[CONTROL] Red neuronal activa: {usar_red}")

        while True:
            estado = camara.obtener_estado()
            distancia = sensor.distancia_cm() if sensor else None
            accion = "detener"
            motivo = ""
            resultado_red = None
            control_diferencial_offset = False
            velocidad_base_control = None

            # =====================================================
            # Reglas de seguridad prioritarias.
            # =====================================================
            if usar_stop and estado.stop_detectado:
                accion = "detener"
                motivo = "STOP detectado"

            elif usar_senales and estado.senial_transito in ("stop", "no_entrar"):
                accion = "detener"
                motivo = f"señal de tránsito: {estado.senial_transito}"

            elif usar_semaforo and estado.semaforo == "rojo":
                accion = "detener"
                motivo = "semáforo rojo"

            elif usar_semaforo and estado.semaforo == "amarillo" and AMARILLO_DETIENE:
                accion = "detener"
                motivo = "semáforo amarillo"

            elif usar_obstaculo and distancia is not None and distancia <= DISTANCIA_OBSTACULO_CM:
                accion = "detener"
                motivo = f"obstáculo a {distancia} cm"
                obstaculo_bloqueado = True

            elif usar_obstaculo and obstaculo_bloqueado and distancia is not None and distancia < DISTANCIA_LIBRE_CM:
                accion = "detener"
                motivo = f"esperando liberar obstáculo ({distancia} cm)"

            else:
                obstaculo_bloqueado = False

                # =================================================
                # Seguimiento de línea.
                # =================================================
                if estado.linea_detectada:
                    ultima_linea_tiempo = time.time()
                    ultimo_offset = estado.linea_offset if estado.linea_offset is not None else ultimo_offset

                    # Siempre se calcula la red para poder mostrar sus salidas,
                    # pero por defecto el movimiento se controla con offset proporcional,
                    # porque es más estable para calibrar una pista con tres líneas.
                    resultado_red = red.predecir(estado.linea_offset, True, distancia)

                    if usar_senales and estado.senial_transito == "precaucion" and SENAL_PRECAUCION_REDUCE_VELOCIDAD:
                        velocidad_base_control = VELOCIDAD_PRECAUCION

                    if usar_red:
                        accion = resultado_red.accion
                        motivo = "red neuronal feed-forward"
                    else:
                        accion = accion_por_offset(estado.linea_offset)
                        control_diferencial_offset = True
                        if velocidad_base_control is not None:
                            motivo = "control por línea central con precaución"
                        else:
                            motivo = "control proporcional por línea central"

                else:
                    tiempo_sin_linea = time.time() - ultima_linea_tiempo
                    if tiempo_sin_linea <= TIEMPO_BUSQUEDA_LINEA:
                        # Busca hacia el último lado donde estaba la línea.
                        if ultimo_offset < 0:
                            accion = "giro_izquierda"
                            motivo = "buscando línea hacia izquierda"
                        else:
                            accion = "giro_derecha"
                            motivo = "buscando línea hacia derecha"
                    else:
                        accion = "detener"
                        motivo = "línea no detectada; detenido para no salir de pista"

            # =====================================================
            # Ejecutar acción.
            # =====================================================
            if motores is not None:
                if control_diferencial_offset and estado.linea_offset is not None:
                    if velocidad_base_control is not None:
                        motores.seguir_linea_por_offset(estado.linea_offset, velocidad_base=velocidad_base_control)
                    else:
                        motores.seguir_linea_por_offset(estado.linea_offset)
                else:
                    motores.ejecutar_accion(accion)

            print(f"Semáforo: {estado.semaforo} | STOP: {estado.stop_detectado} | Señal: {estado.senial_transito} | Distancia: {distancia} cm")
            print(f"Línea detectada: {estado.linea_detectada} | Offset: {estado.linea_offset}")
            if resultado_red is not None:
                print(f"Salidas red neuronal: {resultado_red.salidas}")
            print(f"Modo decisión: {motivo}")
            print(f"Acción: {accion}")
            print("-" * 46)

            time.sleep(PAUSA_CONTROL)

    except KeyboardInterrupt:
        print("\nPrograma detenido por el usuario.")

    finally:
        print("Apagando sistema...")
        if motores is not None:
            motores.cerrar()
        if sensor is not None:
            sensor.cerrar()
        if camara is not None:
            camara.detener()
        print("Sistema apagado correctamente.")


if __name__ == "__main__":
    main()
