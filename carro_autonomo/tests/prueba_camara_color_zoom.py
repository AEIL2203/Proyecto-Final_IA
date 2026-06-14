"""Prueba solo cámara/video. No mueve motores."""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from servidor_video import iniciar_servidor_video

camara = iniciar_servidor_video()

try:
    print("Abre http://IP_DE_LA_RASPBERRY:5000")
    while True:
        print(camara.obtener_estado().como_dict())
        time.sleep(1)
except KeyboardInterrupt:
    camara.detener()
