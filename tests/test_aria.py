# -*- coding: utf-8 -*-
"""
Pruebas automáticas de ARIA 369 (pytest).

  pytest -q

Cubren la API, el agente y el manejo de errores. Las pruebas de visión usan el modelo real
(modelos/clasificador_imagenes.keras) y las imágenes de evidencias/imagenes_prueba/.
"""
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
os.environ.pop("API_TOKEN", None)

import api        # noqa: E402
import inferencia  # noqa: E402

TIENE_VISION = inferencia.RUTA_VISION.exists()
EJEMPLOS = BASE / "ejemplos"


@pytest.fixture()
def cliente():
    api._ventanas.clear()
    return api.app.test_client()


def _jpg(color=(200, 180, 150), tam=(320, 240)):
    b = io.BytesIO()
    Image.new("RGB", tam, color).save(b, "JPEG")
    return b.getvalue()


def _post(c, texto="", imagen=None, estado=None, nombre="foto.jpg"):
    data = {"texto": texto}
    if estado is not None:
        data["estado"] = json.dumps(estado)
    if imagen is not None:
        data["imagen"] = (io.BytesIO(imagen), nombre)
    return c.post("/predecir", data=data, content_type="multipart/form-data")


# ------------------------------------------------------------------ API básica
def test_salud(cliente):
    r = cliente.get("/salud")
    assert r.status_code == 200 and r.json["estado"] == "ok"


def test_texto_conocido(cliente):                         # P01
    r = _post(cliente, "Queremos renovar nuestro logotipo")
    assert r.status_code == 200
    assert r.json["intencion"] == "branding" and r.json["decision"] == "D5"
    assert "Branding" in r.json["respuesta"]


def test_sin_entrada(cliente):                            # P04
    r = _post(cliente, "   ")
    assert r.status_code == 400 and r.json["tipo"] == "sin_entrada"


def test_archivo_invalido(cliente):                       # P05
    r = _post(cliente, "mira", imagen=b"esto no es una imagen")
    assert r.status_code == 400 and r.json["decision"] == "R2"


def test_formato_no_admitido(cliente):
    b = io.BytesIO()
    Image.new("RGB", (100, 100)).save(b, "GIF")
    r = _post(cliente, "", imagen=b.getvalue(), nombre="x.gif")
    assert r.status_code == 400 and "no admitido" in r.json["respuesta"]


def test_archivo_grande(cliente):
    r = _post(cliente, "", imagen=b"0" * (6 * 1024 * 1024))
    assert r.status_code == 413


def test_estado_invalido(cliente):
    r = cliente.post("/predecir", data={"texto": "hola", "estado": "{no json"}, content_type="multipart/form-data")
    assert r.status_code == 400 and r.json["tipo"] == "estado_invalido"


def test_ruta_inexistente(cliente):
    assert cliente.get("/no-existe").status_code == 404


def test_token(cliente, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secreto")
    assert _post(cliente, "hola").status_code == 401
    r = cliente.post("/predecir", data={"texto": "hola"}, headers={"X-API-Key": "secreto"},
                     content_type="multipart/form-data")
    assert r.status_code == 200


def test_limite_de_uso(cliente, monkeypatch):
    monkeypatch.setattr(api, "LIMITE_POR_MINUTO", 3)
    codigos = [_post(cliente, "hola").status_code for _ in range(5)]
    assert codigos[:3] == [200, 200, 200] and codigos[3] == 429


def test_vision_no_disponible(cliente, monkeypatch):      # P06 (servicio caído)
    def falla(_):
        raise inferencia.ServicioNoDisponible("modelo visual caído")
    monkeypatch.setattr(inferencia, "predecir_imagen", falla)
    r = _post(cliente, "", imagen=_jpg())
    assert r.status_code == 200 and r.json["decision"] == "R5"
    r = _post(cliente, "Necesito un logo nuevo", imagen=_jpg())
    assert r.status_code == 200 and "no puedo analizar imágenes" in r.json["respuesta"]


def test_metricas_sin_datos_personales(cliente):
    _post(cliente, "mi correo es persona@empresa.com")
    m = cliente.get("/metricas").json
    assert m["solicitudes"]["predecir"] >= 1
    log = (api.CARPETA_LOGS / "api.jsonl").read_text(encoding="utf-8")
    assert "persona@empresa.com" not in log and "mi correo" not in log


# ------------------------------------------------------------------ agente (flujo conversacional)
def test_flujo_brief_completo(cliente):
    estado = None
    for t in ["Necesitamos un video institucional", "¿Cuánto tardan?", "Lo necesito para marzo", "Sí, agendemos",
              "laura@empresa.com"]:
        r = _post(cliente, t, estado=estado)
        assert r.status_code == 200
        estado = r.json["estado"]
    assert estado["brief"] == {"servicio": "Content & Audiovisual Production", "fecha": True, "contacto": True}
    assert estado["accion_pendiente"] == "brief_entregado"


def test_contexto_si_tras_agenda(cliente):
    e = _post(cliente, "¿Cuánto cuesta?").json["estado"]
    r = _post(cliente, "Sí, por favor", estado=e)
    assert r.json["intencion"] == "contacto_agenda"


def test_escalar_a_humano(cliente):
    e = None
    for t in ["¿Venden computadoras?", "¿Me recomiendas un restaurante?"]:
        r = _post(cliente, t, estado=e)
        e = r.json["estado"]
    assert r.json["decision"] == "D6"


# ------------------------------------------------------------------ visión con el modelo real
@pytest.mark.skipif(not TIENE_VISION, reason="modelo visual no disponible")
@pytest.mark.parametrize("clase", ["logotipo", "punto_de_venta", "espacio_evento", "oficina"])
def test_foto_valida(cliente, clase):                     # P02
    archivo = next((EJEMPLOS).glob(f"{clase}*"))
    r = _post(cliente, "", imagen=archivo.read_bytes(), nombre=archivo.name)
    assert r.status_code == 200 and r.json["clase"] == clase
    assert r.json["decision"] in ("D4", "D2")


@pytest.mark.skipif(not TIENE_VISION, reason="modelo visual no disponible")
def test_texto_mas_foto(cliente):                         # P03
    archivo = next(EJEMPLOS.glob("espacio_evento*"))
    r = _post(cliente, "¿Cuánto cuesta un evento ahí?", imagen=archivo.read_bytes(), nombre=archivo.name)
    assert r.json["decision"] == "D3" and "Events" in r.json["respuesta"] and "cotización" in r.json["respuesta"]
