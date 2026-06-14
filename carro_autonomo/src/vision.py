"""
Procesamiento de visión con OpenCV.

El frame llega corregido desde servidor_video.py:
1. Se captura con sensor completo para reducir zoom/crop.
2. Se intercambian rojo/azul si la cámara lo necesita.
3. Se redimensiona a 640x480.

Aquí se procesa como BGR -> HSV.

Esta versión está ajustada para una pista con tres líneas blancas:
- orilla izquierda
- línea blanca central continua
- orilla derecha

El carro debe seguir la línea central. Además detecta semáforo y señales
básicas por color/forma: STOP/ALTO, NO ENTRAR y PRECAUCIÓN.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from config import (
    AMARILLO_H_MAX,
    AMARILLO_H_MIN,
    AMARILLO_S_MIN,
    AMARILLO_V_MIN,
    ANCHO_AGRUPACION_LINEAS_PX,
    AREA_MAX_AMARILLO_SEMAFORO,
    AREA_MAX_SENAL,
    AREA_MIN_LINEA,
    AREA_MIN_SEMAFORO,
    AREA_MIN_SENAL,
    AREA_MIN_STOP,
    COLOR_LINEA_CARRETERA,
    LINEA_BLANCO_S_MAX,
    LINEA_BLANCO_V_MIN,
    ROI_LINEA_INICIO,
    ROI_SENALES_FIN,
    ROI_SEMAFORO_INICIO,
    ROI_SEMAFORO_FIN,
    SEGUIR_LINEA_CENTRAL,
    LED_SEMAFORO_CIRCULARIDAD_MIN,
    LED_SEMAFORO_EXTENT_MIN,
    LED_SEMAFORO_SOLIDEZ_MIN,
    LED_SEMAFORO_ANCHO_MIN,
    LED_SEMAFORO_ANCHO_MAX,
)


@dataclass
class EstadoVision:
    linea_detectada: bool = False
    linea_offset: float | None = None
    semaforo: str | None = None  # rojo, verde, amarillo o None
    stop_detectado: bool = False
    senial_transito: str | None = None  # stop, no_entrar, precaucion o None
    senial_confianza: float = 0.0
    ultima_actualizacion: float = 0.0

    def como_dict(self) -> dict:
        return {
            "linea_detectada": self.linea_detectada,
            "linea_offset": self.linea_offset,
            "semaforo": self.semaforo,
            "stop_detectado": self.stop_detectado,
            "senial_transito": self.senial_transito,
            "senial_confianza": self.senial_confianza,
            "ultima_actualizacion": self.ultima_actualizacion,
        }


class DetectorVision:
    def __init__(self) -> None:
        self.kernel = np.ones((5, 5), np.uint8)
        self.kernel_chico = np.ones((3, 3), np.uint8)
        self.ultima_linea_x: int | None = None

    # ==========================================================
    # Máscaras de color
    # ==========================================================
    @staticmethod
    def _mascara_rojo(hsv):
        bajo1 = np.array([0, 110, 70])
        alto1 = np.array([10, 255, 255])
        bajo2 = np.array([170, 110, 70])
        alto2 = np.array([179, 255, 255])
        return cv2.inRange(hsv, bajo1, alto1) | cv2.inRange(hsv, bajo2, alto2)

    @staticmethod
    def _mascara_verde(hsv):
        bajo = np.array([40, 70, 70])
        alto = np.array([85, 255, 255])
        return cv2.inRange(hsv, bajo, alto)

    @staticmethod
    def _mascara_amarillo(hsv):
        """Amarillo estricto para reducir falsos positivos por luz solar.

        La luz solar suele producir zonas brillantes pero con baja saturación.
        Por eso se exige saturación alta y un rango de tono amarillo más cerrado.
        """
        bajo = np.array([AMARILLO_H_MIN, AMARILLO_S_MIN, AMARILLO_V_MIN])
        alto = np.array([AMARILLO_H_MAX, 255, 255])
        return cv2.inRange(hsv, bajo, alto)

    @staticmethod
    def _mascara_blanco(hsv):
        return cv2.inRange(
            hsv,
            np.array([0, 0, LINEA_BLANCO_V_MIN]),
            np.array([179, LINEA_BLANCO_S_MAX, 255]),
        )

    @staticmethod
    def _mascara_linea(hsv, color: str):
        color = color.lower().strip()

        if color == "negro":
            return cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, 255, 85]))

        if color == "blanco":
            return DetectorVision._mascara_blanco(hsv)

        if color == "amarillo":
            return DetectorVision._mascara_amarillo(hsv)

        raise ValueError("COLOR_LINEA_CARRETERA debe ser: negro, blanco o amarillo")

    @staticmethod
    def _contornos_grandes(mask, area_min: float):
        contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [c for c in contornos if cv2.contourArea(c) >= area_min]

    @staticmethod
    def _circularidad(contorno) -> float:
        perimetro = cv2.arcLength(contorno, True)
        if perimetro <= 0:
            return 0.0
        area = cv2.contourArea(contorno)
        return float(4.0 * np.pi * area / (perimetro * perimetro))

    # ==========================================================
    # Línea central
    # ==========================================================
    def detectar_linea(self, hsv, frame_bgr):
        alto, ancho = hsv.shape[:2]
        y0 = int(alto * ROI_LINEA_INICIO)
        roi_hsv = hsv[y0:alto, 0:ancho]

        mask = self._mascara_linea(roi_hsv, COLOR_LINEA_CARRETERA)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel_chico)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)

        cv2.rectangle(frame_bgr, (0, y0), (ancho - 1, alto - 1), (255, 255, 255), 1)
        cv2.line(frame_bgr, (ancho // 2, y0), (ancho // 2, alto), (255, 0, 0), 2)

        if SEGUIR_LINEA_CENTRAL:
            return self._detectar_linea_central(mask, frame_bgr, y0, ancho, alto)

        return self._detectar_linea_por_momentos(mask, frame_bgr, y0, ancho, alto)

    def _detectar_linea_por_momentos(self, mask, frame_bgr, y0: int, ancho: int, alto: int):
        momentos = cv2.moments(mask)
        area = momentos["m00"]
        pixeles = int(area / 255) if area else 0

        if area < AREA_MIN_LINEA or momentos["m00"] == 0:
            cv2.putText(frame_bgr, f"Linea: no detectada px={pixeles}", (10, alto - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            return False, None

        cx = int(momentos["m10"] / area)
        cy = int(momentos["m01"] / area) + y0
        offset = (cx - (ancho / 2)) / (ancho / 2)
        offset = max(-1.0, min(1.0, float(offset)))
        self.ultima_linea_x = cx

        cv2.circle(frame_bgr, (cx, cy), 8, (0, 255, 255), -1)
        cv2.putText(frame_bgr, f"Linea offset: {offset:.2f} px={pixeles}", (10, alto - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return True, offset

    def _agrupar_candidatos_por_x(self, candidatos: list[dict]) -> list[dict]:
        if not candidatos:
            return []

        candidatos = sorted(candidatos, key=lambda c: c["cx"])
        grupos: list[list[dict]] = []

        for candidato in candidatos:
            if not grupos:
                grupos.append([candidato])
                continue

            ultimo = grupos[-1]
            area_total = max(sum(c["area"] for c in ultimo), 1)
            cx_grupo = sum(c["cx"] * c["area"] for c in ultimo) / area_total

            if abs(candidato["cx"] - cx_grupo) <= ANCHO_AGRUPACION_LINEAS_PX:
                ultimo.append(candidato)
            else:
                grupos.append([candidato])

        salida = []
        for grupo in grupos:
            area_total = sum(c["area"] for c in grupo)
            if area_total <= 0:
                continue

            cx = int(sum(c["cx"] * c["area"] for c in grupo) / area_total)
            cy = int(sum(c["cy"] * c["area"] for c in grupo) / area_total)
            x_min = min(c["bbox"][0] for c in grupo)
            y_min = min(c["bbox"][1] for c in grupo)
            x_max = max(c["bbox"][0] + c["bbox"][2] for c in grupo)
            y_max = max(c["bbox"][1] + c["bbox"][3] for c in grupo)

            salida.append({
                "area": area_total,
                "cx": cx,
                "cy": cy,
                "bbox": (x_min, y_min, x_max - x_min, y_max - y_min),
                "cantidad": len(grupo),
            })

        return salida

    def _detectar_linea_central(self, mask, frame_bgr, y0: int, ancho: int, alto: int):
        contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidatos = []

        for contorno in contornos:
            area = cv2.contourArea(contorno)
            if area < AREA_MIN_LINEA:
                continue

            momentos = cv2.moments(contorno)
            if momentos["m00"] == 0:
                continue

            cx = int(momentos["m10"] / momentos["m00"])
            cy = int(momentos["m01"] / momentos["m00"]) + y0
            x, y, w, h = cv2.boundingRect(contorno)

            # Evitar manchas muy anchas que suelen venir de reflejos o bordes pegados.
            if w > int(ancho * 0.75) and h < 30:
                continue

            candidatos.append({
                "contorno": contorno,
                "area": area,
                "cx": cx,
                "cy": cy,
                "bbox": (x, y + y0, w, h),
            })

        grupos = self._agrupar_candidatos_por_x(candidatos)

        if not grupos:
            cv2.putText(frame_bgr, "Linea central: no detectada", (10, alto - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            return False, None

        grupos = sorted(grupos, key=lambda g: g["cx"])

        # Dibujar todos los grupos para depuración.
        for grupo in grupos:
            x, y, w, h = grupo["bbox"]
            cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (110, 110, 110), 1)

        centro_img = ancho / 2

        if len(grupos) >= 3:
            # Cuando se ven orilla izquierda + centro + orilla derecha, el centro lógico
            # es el grupo intermedio. Si hay más de 3 por cortes, se ignoran los extremos.
            internos = grupos[1:-1]
            mejor = min(internos, key=lambda g: abs(g["cx"] - centro_img))
            modo = "medio"
        else:
            # Si por curva solo aparecen una o dos líneas, mantener continuidad con
            # la última línea central vista. Si no hay historial, usar centro de imagen.
            referencia = self.ultima_linea_x if self.ultima_linea_x is not None else centro_img
            mejor = min(grupos, key=lambda g: (abs(g["cx"] - referencia), abs(g["cx"] - centro_img)))
            modo = "historial" if self.ultima_linea_x is not None else "centro"

        cx = mejor["cx"]
        cy = mejor["cy"]
        area = mejor["area"]
        x, y, w, h = mejor["bbox"]

        self.ultima_linea_x = cx
        offset = (cx - centro_img) / centro_img
        offset = max(-1.0, min(1.0, float(offset)))

        cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.circle(frame_bgr, (cx, cy), 8, (0, 255, 255), -1)
        cv2.putText(
            frame_bgr,
            f"Linea central offset:{offset:.2f} area={int(area)} grupos={len(grupos)} {modo}",
            (10, alto - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 255, 255),
            2,
        )
        return True, offset

    # ==========================================================
    # Semáforo y señales
    # ==========================================================
    def _filtrar_contornos_senal(self, contornos, area_min=AREA_MIN_SENAL, area_max=AREA_MAX_SENAL):
        filtrados = []
        for c in contornos:
            area = cv2.contourArea(c)
            if area < area_min or area > area_max:
                continue

            x, y, w, h = cv2.boundingRect(c)
            if w <= 0 or h <= 0:
                continue

            proporcion = w / h
            if not (0.45 <= proporcion <= 2.25):
                continue

            circularidad = self._circularidad(c)
            if circularidad < 0.18:
                continue

            filtrados.append(c)
        return filtrados

    def _filtrar_contornos_led_semaforo(self, contornos, color: str):
        """Filtra únicamente objetos con forma de LED de semáforo.

        Esto evita que la luz solar, reflejos, posters u objetos amarillos grandes
        sean detectados como semáforo amarillo. Un LED real suele verse como un
        objeto pequeño/mediano, compacto y casi circular.
        """
        filtrados = []
        color = (color or "").lower().strip()

        for c in contornos:
            area = cv2.contourArea(c)
            if area < AREA_MIN_SEMAFORO:
                continue

            # El amarillo es el más propenso a falsos positivos por luz solar,
            # por eso tiene un máximo de área más estricto.
            if color == "amarillo" and area > AREA_MAX_AMARILLO_SEMAFORO:
                continue
            if color != "amarillo" and area > 3500:
                continue

            x, y, w, h = cv2.boundingRect(c)
            if w <= 0 or h <= 0:
                continue

            if not (LED_SEMAFORO_ANCHO_MIN <= w <= LED_SEMAFORO_ANCHO_MAX):
                continue
            if not (LED_SEMAFORO_ANCHO_MIN <= h <= LED_SEMAFORO_ANCHO_MAX):
                continue

            proporcion = w / h
            if not (0.60 <= proporcion <= 1.55):
                continue

            circularidad = self._circularidad(c)
            if circularidad < LED_SEMAFORO_CIRCULARIDAD_MIN:
                continue

            extent = area / float(w * h)
            if extent < LED_SEMAFORO_EXTENT_MIN:
                continue

            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            if hull_area <= 0:
                continue

            solidez = area / hull_area
            if solidez < LED_SEMAFORO_SOLIDEZ_MIN:
                continue

            filtrados.append(c)

        return filtrados

    def _detectar_no_entrar(self, hsv_zona, frame_bgr, contornos_rojos) -> tuple[bool, float]:
        """Detecta señal básica de NO ENTRAR: zona roja compacta con barra blanca."""
        for c in contornos_rojos:
            area = cv2.contourArea(c)
            x, y, w, h = cv2.boundingRect(c)
            proporcion = w / max(h, 1)
            circularidad = self._circularidad(c)

            if area < AREA_MIN_SENAL or not (0.65 <= proporcion <= 1.45) or circularidad < 0.35:
                continue

            roi = hsv_zona[y:y + h, x:x + w]
            if roi.size == 0:
                continue

            mascara_blanca = self._mascara_blanco(roi)
            contornos_blancos = self._contornos_grandes(mascara_blanca, max(18, area * 0.03))

            for wb in contornos_blancos:
                bx, by, bw, bh = cv2.boundingRect(wb)
                if bh <= 0:
                    continue
                # Barra horizontal blanca dentro del rojo.
                if bw / bh >= 2.0 and bw >= w * 0.35:
                    cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(frame_bgr, "NO ENTRAR", (x, max(25, y - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                    return True, min(1.0, area / AREA_MAX_SENAL)
        return False, 0.0

    def detectar_senales_transito(self, hsv_zona, frame_bgr, contornos_rojos, contornos_amarillos) -> tuple[str | None, float]:
        """Detecta señales básicas adicionales a STOP.

        Soportado:
        - no_entrar: rojo con barra blanca.
        - precaucion: amarillo saturado compacto, por ejemplo triángulo o rombo.

        hsv_zona ya corresponde a la parte superior/media de la imagen, por lo
        que las coordenadas de los contornos coinciden con el frame original.
        """
        no_entrar, conf_no_entrar = self._detectar_no_entrar(hsv_zona, frame_bgr, contornos_rojos)
        if no_entrar:
            return "no_entrar", conf_no_entrar

        # Precaución: se exige que sea más grande que un LED de semáforo.
        # Así evitamos que un LED amarillo pequeño se clasifique como señal de tránsito.
        mejor_area = 0.0
        mejor_bbox = None
        area_min_precaucion = max(AREA_MIN_SENAL, 550)

        for c in contornos_amarillos:
            area = cv2.contourArea(c)
            if area < area_min_precaucion or area > AREA_MAX_SENAL:
                continue

            x, y, w, h = cv2.boundingRect(c)
            proporcion = w / max(h, 1)
            circularidad = self._circularidad(c)

            # Triángulos/rombos compactos. Evita franjas largas de luz.
            if not (0.55 <= proporcion <= 1.85):
                continue
            if circularidad < 0.20:
                continue

            if area > mejor_area:
                mejor_area = area
                mejor_bbox = (x, y, w, h)

        if mejor_bbox is not None:
            x, y, w, h = mejor_bbox
            cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.putText(frame_bgr, "PRECAUCION", (x, max(25, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            return "precaucion", min(1.0, mejor_area / AREA_MAX_SENAL)

        return None, 0.0

    def detectar_stop_y_semaforo(self, hsv, frame_bgr):
        alto, ancho = hsv.shape[:2]

        # ROI especial para semáforo/señales. Se ignora la parte muy alta de la imagen
        # porque ahí suelen aparecer ventanas, reflejos de sol, lámparas o posters.
        y_inicio = int(alto * ROI_SEMAFORO_INICIO)
        y_fin = int(alto * min(ROI_SEMAFORO_FIN, ROI_SENALES_FIN))
        y_inicio = max(0, min(y_inicio, alto - 1))
        y_fin = max(y_inicio + 1, min(y_fin, alto))

        zona_semaforo = hsv[y_inicio:y_fin, 0:ancho]

        # Máscaras dentro del ROI.
        mask_red_roi = self._mascara_rojo(zona_semaforo)
        mask_green_roi = self._mascara_verde(zona_semaforo)
        mask_yellow_roi = self._mascara_amarillo(zona_semaforo)

        mask_red_roi = cv2.morphologyEx(mask_red_roi, cv2.MORPH_OPEN, self.kernel_chico)
        mask_green_roi = cv2.morphologyEx(mask_green_roi, cv2.MORPH_OPEN, self.kernel_chico)
        mask_yellow_roi = cv2.morphologyEx(mask_yellow_roi, cv2.MORPH_OPEN, self.kernel_chico)
        mask_yellow_roi = cv2.morphologyEx(mask_yellow_roi, cv2.MORPH_CLOSE, self.kernel_chico)

        # Convertimos las máscaras al tamaño completo para que las coordenadas de los
        # contornos coincidan con frame_bgr y con hsv completo.
        mask_red = np.zeros((alto, ancho), dtype=np.uint8)
        mask_green = np.zeros((alto, ancho), dtype=np.uint8)
        mask_yellow = np.zeros((alto, ancho), dtype=np.uint8)
        mask_red[y_inicio:y_fin, 0:ancho] = mask_red_roi
        mask_green[y_inicio:y_fin, 0:ancho] = mask_green_roi
        mask_yellow[y_inicio:y_fin, 0:ancho] = mask_yellow_roi

        # Contornos para señales grandes: STOP, NO ENTRAR, PRECAUCIÓN.
        contornos_rojos_senal = self._filtrar_contornos_senal(
            self._contornos_grandes(mask_red, AREA_MIN_SEMAFORO)
        )
        contornos_amarillos_senal = self._filtrar_contornos_senal(
            self._contornos_grandes(mask_yellow, AREA_MIN_SENAL),
            area_min=AREA_MIN_SENAL,
            area_max=AREA_MAX_SENAL,
        )

        # Contornos para LEDs de semáforo. Estos son mucho más estrictos que los de señales.
        contornos_rojos_led = self._filtrar_contornos_led_semaforo(
            self._contornos_grandes(mask_red, AREA_MIN_SEMAFORO),
            "rojo",
        )
        contornos_verdes_led = self._filtrar_contornos_led_semaforo(
            self._contornos_grandes(mask_green, AREA_MIN_SEMAFORO),
            "verde",
        )
        contornos_amarillos_led = self._filtrar_contornos_led_semaforo(
            self._contornos_grandes(mask_yellow, AREA_MIN_SEMAFORO),
            "amarillo",
        )

        stop_detectado = False
        semaforo = None
        senial_transito = None
        senial_confianza = 0.0

        # Dibujar ROI del semáforo para calibración.
        cv2.rectangle(frame_bgr, (0, y_inicio), (ancho - 1, y_fin), (0, 255, 255), 1)

        # STOP / ALTO: zona roja compacta, casi cuadrada, área grande.
        for contorno in contornos_rojos_senal:
            area = cv2.contourArea(contorno)
            x, y, w, h = cv2.boundingRect(contorno)
            proporcion = w / max(h, 1)
            circularidad = self._circularidad(contorno)
            perimetro = cv2.arcLength(contorno, True)
            approx = cv2.approxPolyDP(contorno, 0.04 * perimetro, True)

            if area >= AREA_MIN_STOP and 0.55 <= proporcion <= 1.55 and circularidad >= 0.25 and len(approx) >= 5:
                stop_detectado = True
                senial_transito = "stop"
                senial_confianza = min(1.0, area / AREA_MAX_SENAL)
                cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(frame_bgr, "STOP/ALTO", (x, max(25, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 255), 2)
                break

        if senial_transito is None:
            senial_transito, senial_confianza = self.detectar_senales_transito(
                hsv,
                frame_bgr,
                contornos_rojos_senal,
                contornos_amarillos_senal,
            )

        # Semáforo: color dominante entre LEDs rojos, verdes y amarillos.
        # Importante: aquí NO se usan contornos grandes de señales ni reflejos,
        # solo objetos con forma de LED.
        area_rojo_total = 0 if stop_detectado else sum(cv2.contourArea(c) for c in contornos_rojos_led)
        area_verde_total = sum(cv2.contourArea(c) for c in contornos_verdes_led)
        area_amarillo_total = sum(cv2.contourArea(c) for c in contornos_amarillos_led)

        if area_rojo_total >= AREA_MIN_SEMAFORO and area_rojo_total > area_verde_total and area_rojo_total > area_amarillo_total:
            semaforo = "rojo"
        elif area_verde_total >= AREA_MIN_SEMAFORO and area_verde_total > area_rojo_total and area_verde_total > area_amarillo_total:
            semaforo = "verde"
        elif (
            area_amarillo_total >= AREA_MIN_SEMAFORO
            and area_amarillo_total > area_rojo_total
            and area_amarillo_total > area_verde_total
            and area_amarillo_total <= AREA_MAX_AMARILLO_SEMAFORO
        ):
            semaforo = "amarillo"

        # Dibujar contornos LED aceptados para verificar qué tomó como semáforo.
        for c in contornos_rojos_led:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 0, 255), 1)
        for c in contornos_verdes_led:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 255, 0), 1)
        for c in contornos_amarillos_led:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 255, 255), 1)

        if semaforo == "rojo":
            texto = "Semaforo: ROJO"
            color = (0, 0, 255)
        elif semaforo == "verde":
            texto = "Semaforo: VERDE"
            color = (0, 255, 0)
        elif semaforo == "amarillo":
            texto = "Semaforo: AMARILLO"
            color = (0, 255, 255)
        else:
            texto = "Semaforo: sin detectar"
            color = (200, 200, 200)

        cv2.putText(frame_bgr, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(
            frame_bgr,
            f"LED R:{int(area_rojo_total)} V:{int(area_verde_total)} A:{int(area_amarillo_total)} ROI:{ROI_SEMAFORO_INICIO:.2f}-{ROI_SEMAFORO_FIN:.2f}",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 255, 255),
            1,
        )
        if senial_transito:
            cv2.putText(
                frame_bgr,
                f"Senal: {senial_transito} conf={senial_confianza:.2f}",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2,
            )

        return stop_detectado, semaforo, senial_transito, senial_confianza

    def procesar(self, frame_bgr):
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        linea_detectada, offset = self.detectar_linea(hsv, frame_bgr)
        stop_detectado, semaforo, senial_transito, senial_confianza = self.detectar_stop_y_semaforo(hsv, frame_bgr)

        estado = EstadoVision(
            linea_detectada=linea_detectada,
            linea_offset=offset,
            semaforo=semaforo,
            stop_detectado=stop_detectado,
            senial_transito=senial_transito,
            senial_confianza=senial_confianza,
            ultima_actualizacion=time.time(),
        )

        if stop_detectado:
            cv2.putText(frame_bgr, "ACCION: DETENER POR STOP", (10, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 255), 2)

        return estado, frame_bgr
