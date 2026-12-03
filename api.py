# -*- coding: utf-8 -*-
"""
ARIA 369 · API REST (Flask)

Endpoints
  GET  /salud      Estado del servicio y de los modelos (sin autenticación)
  GET  /metricas   Monitoreo: solicitudes, códigos HTTP, errores y latencias (p50/p95)
  POST /predecir   Agente completo: multipart/form-data con 'texto', 'imagen' y 'estado' (JSON)
  POST /texto      Solo NLP: JSON {"texto": "..."}
  POST /imagen     Solo visión: multipart/form-data con 'imagen'

Seguridad y control
  - API_TOKEN (variable de entorno): si existe, se exige el encabezado X-API-Key.
  - Tamaño máximo de solicitud: 5 MB (413). Formatos de imagen: JPG, PNG, WEBP (400).
  - Límite de uso: 60 solicitudes por minuto por cliente (429).
  - Registro en logs/api.jsonl: fecha, endpoint, estado HTTP, duración y tipo de error.
    No se registran textos, imágenes, correos ni direcciones IP.

Ejecución
  python api.py                      (servidor WSGI waitress, puerto 5000)
  python -m flask --app api run      (servidor de desarrollo)
"""
import hashlib
import hmac
import json
import logging
import os
import statistics
import time
import uuid
from collections import Counter, defaultdict, deque
from pathlib import Path

from flask import Flask, g, jsonify, request

import inferencia as inf
from agente import coordinar, estado_inicial, REGLAS

VERSION = "1.0.0"
MAX_MB = 5
LIMITE_POR_MINUTO = int(os.environ.get("LIMITE_POR_MINUTO", "60"))
INICIO = time.time()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
app.json.ensure_ascii = False

# --------------------------------------------------------------------- registro y monitoreo
CARPETA_LOGS = Path(os.environ.get("CARPETA_LOGS", Path(__file__).resolve().parent / "logs"))
CARPETA_LOGS.mkdir(exist_ok=True)
registro = logging.getLogger("aria369.api")
registro.setLevel(logging.INFO)
if not registro.handlers:
    h = logging.FileHandler(CARPETA_LOGS / "api.jsonl", encoding="utf-8")
    h.setFormatter(logging.Formatter("%(message)s"))
    registro.addHandler(h)
    registro.addHandler(logging.StreamHandler())

METRICAS = {"solicitudes": Counter(), "estados": Counter(), "errores": Counter(),
            "latencias": defaultdict(lambda: deque(maxlen=500)), "decisiones": Counter()}
_ventanas = defaultdict(deque)


def _cliente():
    ip = request.headers.get("CF-Connecting-IP") or request.headers.get("X-Forwarded-For", request.remote_addr or "")
    return hashlib.sha256(ip.split(",")[0].encode()).hexdigest()[:12]   # seudónimo en memoria, nunca en disco


@app.before_request
def _antes():
    g.t0 = time.perf_counter()
    g.id = uuid.uuid4().hex[:10]
    g.error = None
    if request.endpoint in ("salud", None):
        return None
    clave = os.environ.get("API_TOKEN", "")
    if clave and not hmac.compare_digest(request.headers.get("X-API-Key", ""), clave):
        g.error = "no_autorizado"
        return jsonify(error="No autorizado. Falta o es incorrecta la clave X-API-Key."), 401
    ventana, ahora = _ventanas[_cliente()], time.time()
    while ventana and ahora - ventana[0] > 60:
        ventana.popleft()
    if len(ventana) >= LIMITE_POR_MINUTO:
        g.error = "limite_de_uso"
        return jsonify(error="Demasiadas solicitudes. Intenta de nuevo en un minuto."), 429
    ventana.append(ahora)
    return None


@app.after_request
def _despues(resp):
    ms = round((time.perf_counter() - g.get("t0", time.perf_counter())) * 1000, 1)
    ep = request.endpoint or "desconocido"
    METRICAS["solicitudes"][ep] += 1
    METRICAS["estados"][str(resp.status_code)] += 1
    METRICAS["latencias"][ep].append(ms)
    if g.get("error"):
        METRICAS["errores"][g.error] += 1
    resp.headers["X-Request-ID"] = g.get("id", "")
    registro.info(json.dumps({"fecha": time.strftime("%Y-%m-%dT%H:%M:%S"), "id": g.get("id"), "endpoint": ep,
                              "metodo": request.method, "estado": resp.status_code, "ms": ms,
                              "error": g.get("error"), "decision": g.get("decision"),
                              "con_texto": g.get("con_texto"), "con_imagen": g.get("con_imagen")}, ensure_ascii=False))
    return resp


def _error(tipo, mensaje, codigo):
    g.error = tipo
    return jsonify(error=mensaje, tipo=tipo, id_solicitud=g.get("id")), codigo


# --------------------------------------------------------------------- endpoints
@app.get("/salud")
def salud():
    return jsonify(estado="ok", version=VERSION, modelos=inf.estado_modelos(),
                   activo_desde_s=round(time.time() - INICIO), reglas_agente=len(REGLAS))


@app.get("/metricas")
def metricas():
    lat = {}
    for ep, valores in METRICAS["latencias"].items():
        v = sorted(valores)
        if v:
            lat[ep] = {"n": len(v), "p50_ms": round(statistics.median(v), 1),
                       "p95_ms": round(v[min(len(v) - 1, int(0.95 * len(v)))], 1), "max_ms": v[-1]}
    return jsonify(solicitudes=dict(METRICAS["solicitudes"]), estados_http=dict(METRICAS["estados"]),
                   errores=dict(METRICAS["errores"]), decisiones_agente=dict(METRICAS["decisiones"]), latencias=lat)


@app.post("/predecir")
def predecir():
    texto = (request.form.get("texto") or "").strip()[:1000]
    archivo = request.files.get("imagen")
    imagen = archivo.read() if archivo and archivo.filename else None
    g.con_texto, g.con_imagen = bool(texto), bool(imagen)
    try:
        estado = json.loads(request.form.get("estado") or "null") or estado_inicial()
        if not isinstance(estado, dict) or "brief" not in estado:
            raise ValueError
    except ValueError:
        return _error("estado_invalido", "El estado de la conversación no tiene un formato válido.", 400)
    if not texto and not imagen:
        return _error("sin_entrada", "Escribe una consulta o adjunta una imagen.", 400)
    try:
        r = coordinar(texto, imagen, estado)
    except inf.ServicioNoDisponible as e:
        return _error("servicio_no_disponible", str(e), 503)
    except Exception:
        registro.exception("error_inferencia id=%s", g.id)
        return _error("error_interno", "No fue posible procesar la solicitud. Intenta de nuevo.", 500)
    g.decision = r.get("decision")
    METRICAS["decisiones"][r.get("decision")] += 1
    if r.get("error") == "imagen_invalida":
        g.error = "imagen_invalida"
        return jsonify(r | {"id_solicitud": g.id}), 400
    return jsonify(r | {"id_solicitud": g.id})


@app.post("/texto")
def texto():
    datos = request.get_json(silent=True) or {}
    t = str(datos.get("texto", "")).strip()[:1000]
    g.con_texto = bool(t)
    if not t:
        return _error("sin_entrada", "Envía un JSON con el campo 'texto'.", 400)
    return jsonify(inf.predecir_texto(t) | {"id_solicitud": g.id})


@app.post("/imagen")
def imagen():
    archivo = request.files.get("imagen")
    g.con_imagen = bool(archivo)
    if not archivo:
        return _error("sin_entrada", "Adjunta un archivo en el campo 'imagen'.", 400)
    try:
        return jsonify(inf.predecir_imagen(archivo.read()) | {"id_solicitud": g.id})
    except inf.EntradaInvalida as e:
        return _error("imagen_invalida", str(e), 400)
    except inf.ServicioNoDisponible as e:
        return _error("servicio_no_disponible", str(e), 503)


@app.errorhandler(413)
def demasiado_grande(_):
    return _error("archivo_grande", f"El archivo supera el máximo de {MAX_MB} MB.", 413)


@app.errorhandler(404)
def no_encontrado(_):
    return _error("ruta_inexistente", "Ruta no encontrada. Consulta /salud.", 404)


@app.errorhandler(405)
def metodo_no_permitido(_):
    return _error("metodo_no_permitido", "Método no permitido en esta ruta.", 405)


def iniciar(puerto=5000, host="0.0.0.0"):
    inf.precargar()
    try:
        from waitress import serve
        serve(app, host=host, port=puerto, threads=4)
    except ImportError:
        app.run(host=host, port=puerto, debug=False)


if __name__ == "__main__":
    iniciar(int(os.environ.get("PUERTO", "5000")))
