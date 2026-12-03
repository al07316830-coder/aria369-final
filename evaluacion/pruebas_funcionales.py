# -*- coding: utf-8 -*-
"""
Pruebas funcionales de la aplicación integrada (API + agente + modelos) por HTTP.

  python evaluacion/pruebas_funcionales.py                    # levanta la API local (waitress) y la prueba
  python evaluacion/pruebas_funcionales.py --url https://...  # prueba una API publicada (Cloudflare Tunnel)

Genera evidencias/pruebas_funcionales.json y .csv con: id, caso, entrada, resultado esperado,
resultado obtenido, código HTTP, tiempo medido y estado (aprobado/fallido).
"""
import argparse
import io
import json
import os
import sys
import threading
import time
from pathlib import Path

import requests
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
EJ = BASE / "ejemplos"


def levantar_api_local(puerto=5077):
    os.environ["API_TOKEN"] = os.environ.get("API_TOKEN", "clave-de-prueba")
    import api
    from waitress import create_server
    api.inf.precargar()
    srv = create_server(api.app, host="127.0.0.1", port=puerto, threads=4)
    threading.Thread(target=srv.run, daemon=True).start()
    time.sleep(1)
    return f"http://127.0.0.1:{puerto}"


def foto(nombre):
    return (EJ / nombre).read_bytes()


def caso(url, token, id_, nombre, texto="", imagen=None, estado=None, esperado="", validar=None, headers=None,
         ruta="/predecir", metodo="post"):
    h = {"X-API-Key": token} if headers is None else headers
    data = {"texto": texto}
    if estado is not None:
        data["estado"] = json.dumps(estado)
    files = {"imagen": ("foto.jpg", imagen, "image/jpeg")} if imagen is not None else None
    t0 = time.perf_counter()
    if metodo == "get":
        r = requests.get(url + ruta, headers=h, timeout=60)
    else:
        r = requests.post(url + ruta, data=data, files=files, headers=h, timeout=60)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    try:
        j = r.json()
    except ValueError:
        j = {}
    ok, obtenido = validar(r.status_code, j)
    return {"id": id_, "caso": nombre, "entrada": (texto or "—") + (" + imagen" if imagen is not None else ""),
            "esperado": esperado, "obtenido": obtenido, "http": r.status_code, "ms": ms,
            "estado": "aprobado" if ok else "fallido", "_json": j}


def ejecutar(url, token):
    R = []
    est = lambda j: j.get("estado")
    R.append(caso(url, token, "P01", "Texto conocido", "Queremos renovar el logotipo de la empresa",
                  esperado="Intención branding y respuesta de Branding",
                  validar=lambda c, j: (c == 200 and j.get("intencion") == "branding",
                                        f"{j.get('intencion')} ({j.get('fuente')}, {j.get('confianza_texto')}) · {j.get('decision')}")))
    for k, (clase, archivo) in enumerate([("logotipo", "logotipo.jpg"), ("punto_de_venta", "punto_de_venta.jpg"),
                                          ("espacio_evento", "espacio_evento.jpg"), ("oficina", "oficina.jpg")]):
        R.append(caso(url, token, f"P02{'abcd'[k]}", f"Foto válida · {clase}", imagen=foto(archivo),
                      esperado=f"Clase {clase} y servicio correspondiente",
                      validar=lambda c, j, cl=clase: (c == 200 and j.get("clase") == cl,
                                                      f"{j.get('clase')} ({j.get('confianza_imagen')}) · {j.get('decision')}")))
    R.append(caso(url, token, "P03", "Texto + foto", "¿Cuánto cuesta un evento en este lugar?", imagen=foto("espacio_evento.jpg"),
                  esperado="Respuesta coordinada: Events + política de cotización (D3)",
                  validar=lambda c, j: (c == 200 and j.get("decision") == "D3",
                                        f"{j.get('decision')} · {j.get('clase')} + {j.get('intencion')}")))
    R.append(caso(url, token, "P04", "Sin entrada", "  ", esperado="HTTP 400 con advertencia comprensible",
                  validar=lambda c, j: (c == 400 and j.get("tipo") == "sin_entrada", f"{c} · {j.get('error')}")))
    R.append(caso(url, token, "P05", "Archivo inválido", "mira esto", imagen=b"%PDF-1.4 no es una imagen",
                  esperado="Rechazo controlado (R2)",
                  validar=lambda c, j: (c == 400 and j.get("decision") == "R2", f"{c} · {j.get('respuesta')}")))
    b = io.BytesIO(); Image.new("RGB", (60, 60)).save(b, "GIF")
    R.append(caso(url, token, "P05b", "Formato no admitido (GIF)", imagen=b.getvalue(), esperado="Rechazo controlado",
                  validar=lambda c, j: (c == 400, f"{c} · {j.get('respuesta')}")))
    R.append(caso(url, token, "P06", "Archivo mayor a 5 MB", imagen=b"0" * (6 * 1024 * 1024), esperado="HTTP 413",
                  validar=lambda c, j: (c == 413, f"{c} · {j.get('error')}")))
    R.append(caso(url, token, "P07", "Foto ambigua (baja confianza)", imagen=foto("ambigua.jpg"),
                  esperado="Advertencia de incertidumbre con 2 opciones (D2)",
                  validar=lambda c, j: (c == 200 and j.get("decision") == "D2",
                                        f"{j.get('decision')} · {j.get('clase')} {j.get('confianza_imagen')} / {j.get('segunda_clase')} {j.get('confianza_segunda')}")))
    R.append(caso(url, token, "P07b", "Texto contradice la foto", "Les comparto una imagen de nuestra tienda",
                  imagen=foto("conflicto_tienda.jpg"), esperado="Pedir confirmación antes de canalizar (D1)",
                  validar=lambda c, j: (c == 200 and j.get("decision") in ("D1", "D2"),
                                        f"{j.get('decision')} · imagen {j.get('clase')} {j.get('confianza_imagen')}")))
    R.append(caso(url, token, "P09", "Clave de API incorrecta", "hola", headers={"X-API-Key": "incorrecta"},
                  esperado="HTTP 401", validar=lambda c, j: (c == 401, f"{c} · {j.get('error')}")))
    R.append(caso(url, token, "P10", "Fuera de dominio", "¿Me recomiendas una aseguradora para mi coche?",
                  esperado="No se atiende como consulta del negocio",
                  validar=lambda c, j: (j.get("intencion") == "fuera_de_dominio", f"{j.get('intencion')} · {j.get('decision')}")))
    # P11 · flujo completo del brief (5 turnos)
    e, pasos, t0 = None, [], time.perf_counter()
    for t in ["Necesitamos un video institucional", "¿Cuánto tardan?", "Lo necesito para marzo", "Sí, agendemos",
              "contacto@empresa.com"]:
        r = requests.post(url + "/predecir", data={"texto": t, "estado": json.dumps(e)}, headers={"X-API-Key": token}, timeout=60).json()
        e = r["estado"]; pasos.append(r["decision"])
    R.append({"id": "P11", "caso": "Conversación completa (5 turnos)", "entrada": "video → tiempos → fecha → sí → correo",
              "esperado": "Brief con servicio, fecha y contacto entregado al consultor",
              "obtenido": f"{'→'.join(pasos)} · {e['accion_pendiente']}", "http": 200,
              "ms": round((time.perf_counter() - t0) * 1000, 1),
              "estado": "aprobado" if e["accion_pendiente"] == "brief_entregado" else "fallido"})
    R.append(caso(url, token, "P12", "Monitoreo", ruta="/metricas", metodo="get", esperado="Contadores y latencias",
                  validar=lambda c, j: (c == 200 and "latencias" in j, f"{sum(j.get('solicitudes', {}).values())} solicitudes registradas")))
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url"); ap.add_argument("--token", default=os.environ.get("API_TOKEN", ""))
    a = ap.parse_args()
    url = a.url.rstrip("/") if a.url else levantar_api_local()
    token = a.token or os.environ.get("API_TOKEN", "")
    R = ejecutar(url, token)
    import pandas as pd
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "_json"} for r in R])
    print(df.to_string(index=False))
    sufijo = "_publica" if a.url else ""
    (BASE / "evidencias").mkdir(exist_ok=True)
    df.to_csv(BASE / "evidencias" / f"pruebas_funcionales{sufijo}.csv", index=False)
    json.dump({"fecha": time.strftime("%Y-%m-%d %H:%M"), "url": url if a.url else "API local (waitress)", "casos": R},
              open(BASE / "evidencias" / f"pruebas_funcionales{sufijo}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Aprobadas: {(df.estado == 'aprobado').sum()}/{len(df)}")
