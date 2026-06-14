# ============================================================
# Pines GPIO BCM - L298N
# ============================================================
# Canal A: lado izquierdo
IN1 = 5
IN2 = 6
ENA = 12

# Canal B: lado derecho
IN3 = 13
IN4 = 19
ENB = 26

# Si algún lado avanza al revés, cambia a True.
INVERTIR_MOTOR_IZQUIERDO = False
INVERTIR_MOTOR_DERECHO = False

# ============================================================
# Sensor ultrasónico HC-SR04
# ============================================================
TRIG = 23
ECHO = 24
DISTANCIA_OBSTACULO_CM = 22.0
DISTANCIA_LIBRE_CM = 28.0
DISTANCIA_MAXIMA_CM = 250.0

# ============================================================
# Cámara IMX219 / Picamera2.
# ============================================================
ANCHO_VIDEO = 640
ALTO_VIDEO = 480
ANCHO_SENSOR = 3280
ALTO_SENSOR = 2464
FPS = 10
FORMATO_CAMARA = "BGR888"
INTERCAMBIAR_ROJO_AZUL = True
JPEG_QUALITY = 80

# ============================================================
# Visión - línea/carretera
# ============================================================
# Para pista de cartulina negra con masking blanco central.
COLOR_LINEA_CARRETERA = "blanco"  

ROI_LINEA_INICIO = 0.50

# Área mínima de píxeles detectados para aceptar una línea.
AREA_MIN_LINEA = 160

# Rango flexible para detectar masking blanco con sombra.
LINEA_BLANCO_V_MIN = 95
LINEA_BLANCO_S_MAX = 170

# Si hay varias líneas blancas, se prefiere la más cercana al centro.
SEGUIR_LINEA_CENTRAL = True

# ============================================================
# Visión - semáforo y STOP
# ============================================================
AREA_MIN_SEMAFORO = 80
AREA_MIN_STOP = 900
AMARILLO_DETIENE = True
USAR_SENALES_TRANSITO = True
SENAL_PRECAUCION_REDUCE_VELOCIDAD = True
VELOCIDAD_PRECAUCION = 0.30

# ============================================================
# Control de movimiento
# ============================================================
VELOCIDAD_BASE = 0.42
VELOCIDAD_CURVA_LENTA = 0.32
VELOCIDAD_CURVA_RAPIDA = 0.65
VELOCIDAD_GIRO = 0.55
VELOCIDAD_RETROCESO = 0.42
VELOCIDAD_BUSQUEDA = 0.38
VELOCIDAD_MINIMA_MOTOR = 0.35

# Umbrales de offset para curvas.
OFFSET_CURVA_SUAVE = 0.06
OFFSET_CURVA_FUERTE = 0.22

# Si pierde línea por poco tiempo, busca hacia el último lado detectado.
TIEMPO_BUSQUEDA_LINEA = 1.1

# Retardo principal del loop.
PAUSA_CONTROL = 0.08


# Control diferencial proporcional para seguir la línea central.
# Mientras mayor sea GANANCIA_OFFSET, más agresivo gira.
GANANCIA_OFFSET = 0.50
CORRECCION_MAXIMA = 0.28

# Cuando la pista tiene tres líneas blancas, se agrupan los contornos y
# se selecciona la línea del medio, ignorando las orillas.
ANCHO_AGRUPACION_LINEAS_PX = 70

# ============================================================
# Modos del proyecto
# ============================================================
USAR_RED_NEURONAL = False
USAR_SEMAFORO = True
USAR_STOP = True
USAR_OBSTACULO = True

# Ruta del modelo entrenado. Si no existe, se usa una red inicial por reglas.
RUTA_MODELO_RED = "data/modelo_red_neuronal.json"

# ============================================================
# Visión - señales de tránsito básicas
# ============================================================
# Señales soportadas por visión básica de color/forma:
# - STOP / ALTO: rojo compacto, detiene.
# - NO ENTRAR: rojo circular con barra blanca, detiene.
# - PRECAUCIÓN: amarillo real saturado, reduce velocidad o detiene si se configura.
# confundirlas con líneas de pista o reflejos en el suelo.
AREA_MIN_SENAL = 180
AREA_MAX_SENAL = 4500
ROI_SENALES_FIN = 0.72

# Amarillo estricto para semáforo/señales: evita sol/reflejos amarillentos.
AMARILLO_H_MIN = 20
AMARILLO_H_MAX = 36
AMARILLO_S_MIN = 170
AMARILLO_V_MIN = 145

# Filtro extra: si una mancha amarilla es demasiado grande, no se toma como semáforo.
AREA_MAX_AMARILLO_SEMAFORO = 1400

# ROI específica para semáforo: evita que reflejos/objetos amarillos en la parte muy alta
# de la imagen se tomen como semáforo. El semáforo debe verse entre estas franjas.
ROI_SEMAFORO_INICIO = 0.18
ROI_SEMAFORO_FIN = 0.72

# Filtros de forma para LED de semáforo. Ayudan a evitar falsos positivos por sol.
LED_SEMAFORO_CIRCULARIDAD_MIN = 0.45
LED_SEMAFORO_EXTENT_MIN = 0.42
LED_SEMAFORO_SOLIDEZ_MIN = 0.65
LED_SEMAFORO_ANCHO_MIN = 6
LED_SEMAFORO_ANCHO_MAX = 80
