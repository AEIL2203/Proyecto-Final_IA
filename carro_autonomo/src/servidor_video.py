"""Servidor Flask para video en vivo desde la cámara del carro."""

from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
from flask import Flask, Response, jsonify
from picamera2 import Picamera2

from config import (
    ALTO_SENSOR,
    ALTO_VIDEO,
    ANCHO_SENSOR,
    ANCHO_VIDEO,
    FORMATO_CAMARA,
    FPS,
    INTERCAMBIAR_ROJO_AZUL,
    JPEG_QUALITY,
)
from vision import DetectorVision, EstadoVision

app = Flask(__name__)
_camara = None


class CamaraServidor:
    def __init__(self) -> None:
        self.picam2: Optional[Picamera2] = None
        self.detector = DetectorVision()
        self.estado = EstadoVision()
        self.frame_jpeg: bytes | None = None
        self.frame_bgr = None
        self.lock = threading.Lock()
        self.activo = False
        self.thread_captura: threading.Thread | None = None

    def iniciar(self) -> None:
        if self.activo:
            return

        self.picam2 = Picamera2()
        frame_duration = int(1000000 / FPS)

        config = self.picam2.create_video_configuration(
            main={
                "size": (ANCHO_SENSOR, ALTO_SENSOR),
                "format": FORMATO_CAMARA,
            },
            sensor={
                "output_size": (ANCHO_SENSOR, ALTO_SENSOR),
                "bit_depth": 10,
            },
            controls={
                "FrameDurationLimits": (frame_duration, frame_duration),
                "ScalerCrop": (0, 0, ANCHO_SENSOR, ALTO_SENSOR),
            },
        )

        self.picam2.configure(config)
        self.picam2.start()
        time.sleep(2)

        self.activo = True
        self.thread_captura = threading.Thread(target=self._capturar_loop, daemon=True)
        self.thread_captura.start()

    def _capturar_loop(self) -> None:
        while self.activo:
            try:
                frame = self.picam2.capture_array()

                # Corrección comprobada para rojo/azul invertidos.
                if INTERCAMBIAR_ROJO_AZUL:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                frame_bgr = cv2.resize(frame, (ANCHO_VIDEO, ALTO_VIDEO), interpolation=cv2.INTER_AREA)
                estado, frame_resultado = self.detector.procesar(frame_bgr)

                ok, buffer = cv2.imencode(
                    ".jpg",
                    frame_resultado,
                    [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
                )

                if ok:
                    with self.lock:
                        self.estado = estado
                        self.frame_bgr = frame_resultado
                        self.frame_jpeg = buffer.tobytes()
            except Exception as e:
                print(f"[CAMARA] Error capturando frame: {e}")
                time.sleep(0.2)

    def obtener_estado(self) -> EstadoVision:
        with self.lock:
            return self.estado

    def generar_frames(self):
        while True:
            with self.lock:
                frame = self.frame_jpeg

            if frame is None:
                time.sleep(0.05)
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )

    def detener(self) -> None:
        self.activo = False
        time.sleep(0.2)
        if self.picam2 is not None:
            try:
                self.picam2.stop()
            except Exception:
                pass


@app.route("/")
def index():
    return """
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <title>Carro autónomo Raspberry Pi</title>
        <style>
            body { background:#111; color:#fff; text-align:center; font-family:Arial,sans-serif; }
            img { width:640px; max-width:95%; border:3px solid #fff; border-radius:10px; }
            .box { margin: 10px auto; max-width: 720px; text-align:left; background:#222; padding:12px; border-radius:8px; }
            code { color:#95ff95; }
        </style>
    </head>
    <body>
        <h1>Carro autónomo Raspberry Pi - Cámara IMX219</h1>
        <h2>Video en vivo con detección de línea, semáforo y STOP</h2>
        <img src="/video_feed" />
        <div class="box">
            <h3>Estado</h3>
            <pre id="estado">Cargando...</pre>
        </div>
        <script>
            async function cargarEstado() {
                try {
                    const r = await fetch('/estado');
                    const d = await r.json();
                    document.getElementById('estado').textContent = JSON.stringify(d, null, 2);
                } catch (e) {}
            }
            setInterval(cargarEstado, 700);
            cargarEstado();
        </script>
    </body>
    </html>
    """


@app.route("/video_feed")
def video_feed():
    return Response(_camara.generar_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/estado")
def estado():
    return jsonify(_camara.obtener_estado().como_dict())


def iniciar_servidor_video() -> CamaraServidor:
    global _camara
    _camara = CamaraServidor()
    _camara.iniciar()

    hilo = threading.Thread(
        target=lambda: app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False),
        daemon=True,
    )
    hilo.start()
    print("[VIDEO] Servidor iniciado en http://IP_DE_LA_RASPBERRY:5000")
    return _camara
