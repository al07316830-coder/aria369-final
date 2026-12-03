# -*- coding: utf-8 -*-
"""
ARIA 369 · Servicios de inferencia

Carga una sola vez los modelos entrenados y expone dos funciones que el agente usa
como herramientas:

  predecir_texto(texto)   -> intención, confianza y fuente (SVM o reglas del Avance 1)
  predecir_imagen(bytes)  -> clase visual, confianza y segunda opción

Modelos:
  modelos/pipeline_texto.joblib      Pipeline TF-IDF + SVM lineal calibrado (Avance 2)
  modelos/clasificador_imagenes.keras EfficientNetB0 con transferencia de aprendizaje (Avance 2)
  modelos/clases.json                 Orden exacto de las clases visuales del entrenamiento
"""
import io
import json
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

BASE = Path(__file__).resolve().parent
RUTA_TEXTO = BASE / "modelos" / "pipeline_texto.joblib"
RUTA_VISION = Path(os.environ.get("ARIA_MODELO_VISION", BASE / "modelos" / "clasificador_imagenes.keras"))
RUTA_CLASES = BASE / "modelos" / "clases.json"

TAM = 224
FORMATOS_VALIDOS = {"JPEG", "PNG", "WEBP"}
LADO_MIN, LADO_MAX = 32, 8000

_lock = threading.Lock()
_texto = None
_vision = None
_reglas = None


class EntradaInvalida(ValueError):
    """La entrada del usuario no se puede procesar (se responde 400)."""


class ServicioNoDisponible(RuntimeError):
    """Un modelo no está disponible (se responde 503)."""


# --------------------------------------------------------------------- carga
def _cargar_texto():
    global _texto, _reglas
    if _texto is None:
        with _lock:
            if _texto is None:
                import joblib
                from aria.reglas import ChatbotArtroom
                try:
                    _texto = joblib.load(RUTA_TEXTO)
                except Exception:
                    # Si el archivo no existe o fue creado con otra versión de scikit-learn,
                    # se reentrena con el mismo conjunto de datos y configuración (≈10 s).
                    from entrenar_modelo_texto import entrenar_y_guardar
                    _texto = entrenar_y_guardar(evaluar=False)
                _reglas = ChatbotArtroom()
    return _texto, _reglas


def _cargar_vision():
    global _vision
    if _vision is None:
        with _lock:
            if _vision is None:
                if not RUTA_VISION.exists():
                    raise ServicioNoDisponible("El modelo visual no está disponible en el servidor.")
                import tensorflow as tf
                modelo = tf.keras.models.load_model(RUTA_VISION, compile=False)
                clases = json.loads(RUTA_CLASES.read_text(encoding="utf-8"))
                _vision = (modelo, clases)
    return _vision


def precargar():
    """Carga ambos modelos al iniciar el servicio (evita que la primera consulta tarde más)."""
    _cargar_texto()
    try:
        modelo, _ = _cargar_vision()
        modelo.predict(np.zeros((1, TAM, TAM, 3), dtype=np.float32), verbose=0)   # calentamiento
    except ServicioNoDisponible:
        pass


def estado_modelos():
    return {"texto": _texto is not None, "vision": _vision is not None,
            "vision_en_disco": RUTA_VISION.exists()}


# --------------------------------------------------------------------- texto
def predecir_texto(texto: str) -> dict:
    """Clasificación híbrida del Avance 2: SVM calibrado y, si su confianza es menor
    al umbral validado (0.40), las reglas del Avance 1 como respaldo."""
    paquete, reglas = _cargar_texto()
    pipeline, umbral = paquete["pipeline"], paquete["umbral"]
    from aria.nlp import preprocesar
    proba = pipeline.predict_proba([texto])[0]
    orden = proba.argsort()[::-1]
    clases = pipeline.classes_
    clase, conf = clases[orden[0]], float(proba[orden[0]])
    if conf >= umbral:
        intencion, fuente = clase, "SVM"
    else:
        i, _ = reglas.identificar_intencion(texto)
        intencion, fuente = ("fuera_de_dominio", "umbral") if i == "fallback" else (i, "reglas")
    return {
        "intencion": intencion, "fuente": fuente,
        "confianza_texto": round(conf, 3),
        "alternativas_texto": [{"intencion": clases[k], "probabilidad": round(float(proba[k]), 3)} for k in orden[:3]],
        "raices": preprocesar(texto),
    }


# --------------------------------------------------------------------- imagen
def validar_imagen(datos: bytes) -> Image.Image:
    if not datos:
        raise EntradaInvalida("El archivo de imagen está vacío.")
    try:
        im = Image.open(io.BytesIO(datos))
        formato = im.format
        im.verify()                               # detecta archivos dañados
        im = Image.open(io.BytesIO(datos))
    except (UnidentifiedImageError, OSError):
        raise EntradaInvalida("El archivo no es una imagen válida.")
    if formato not in FORMATOS_VALIDOS:
        raise EntradaInvalida(f"Formato {formato} no admitido. Usa JPG, PNG o WEBP.")
    if min(im.size) < LADO_MIN or max(im.size) > LADO_MAX:
        raise EntradaInvalida(f"La imagen debe medir entre {LADO_MIN} y {LADO_MAX} píxeles por lado.")
    return im


def predecir_imagen(datos: bytes) -> dict:
    im = validar_imagen(datos)
    modelo, clases = _cargar_vision()
    # Mismo preprocesamiento del entrenamiento: RGB, 224 x 224, píxeles 0-255
    # (la normalización de EfficientNet está incluida dentro del modelo).
    x = np.asarray(im.convert("RGB").resize((TAM, TAM), Image.BILINEAR), dtype=np.float32)[None, ...]
    proba = modelo.predict(x, verbose=0)[0]
    orden = proba.argsort()[::-1]
    return {
        "clase": clases[orden[0]], "confianza_imagen": round(float(proba[orden[0]]), 3),
        "segunda_clase": clases[orden[1]], "confianza_segunda": round(float(proba[orden[1]]), 3),
    }
