# -*- coding: utf-8 -*-
"""
Desempeño y escalabilidad de la API (por HTTP, servidor waitress con 4 hilos).

1. Latencia por tipo de solicitud (30 repeticiones): solo texto, solo imagen, texto + imagen.
2. Carga concurrente: 1, 2, 4 y 8 clientes simultáneos enviando texto + imagen (40 solicitudes).
3. Reevaluación del clasificador visual a través de la API con las 180 imágenes de prueba
   (comprueba que el preprocesamiento de producción reproduce las métricas del Avance 2).

  python evaluacion/desempeno.py --imagenes /ruta/test   ->  evidencias/desempeno.json
"""
import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from evaluacion.pruebas_funcionales import levantar_api_local   # noqa: E402


def medir(url, token, texto, imagen):
    files = {"imagen": ("f.jpg", imagen, "image/jpeg")} if imagen else None
    t0 = time.perf_counter()
    r = requests.post(url + "/predecir", data={"texto": texto}, files=files, headers={"X-API-Key": token}, timeout=120)
    return (time.perf_counter() - t0) * 1000, r


def resumen(v):
    v = sorted(v)
    return {"n": len(v), "media_ms": round(statistics.mean(v), 1), "p50_ms": round(statistics.median(v), 1),
            "p95_ms": round(v[int(0.95 * (len(v) - 1))], 1), "max_ms": round(v[-1], 1)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--imagenes"); a = ap.parse_args()
    token = "clave-de-prueba"
    import os; os.environ["API_TOKEN"] = token; os.environ["LIMITE_POR_MINUTO"] = "100000"  # sin límite para medir capacidad
    url = levantar_api_local(5088)
    img = (BASE / "ejemplos" / "espacio_evento.jpg").read_bytes()
    medir(url, token, "hola", img)  # calentamiento
    out = {"entorno": "contenedor Linux, CPU (sin GPU), waitress 4 hilos"}

    lat = {}
    for nombre, t, im in [("solo_texto", "¿Cuánto cuesta un video institucional?", None),
                          ("solo_imagen", "", img), ("texto_e_imagen", "¿Cuánto cuesta un evento aquí?", img)]:
        tot, nlp, vis = [], [], []
        for _ in range(30):
            ms, r = medir(url, token, t, im)
            j = r.json(); tot.append(ms)
            nlp.append(j["tiempos"].get("nlp_ms", 0)); vis.append(j["tiempos"].get("vision_ms", 0))
        lat[nombre] = {"total_http": resumen(tot), "nlp_ms_media": round(statistics.mean(nlp), 1),
                       "vision_ms_media": round(statistics.mean(vis), 1)}
        print(nombre, lat[nombre])
    out["latencia"] = lat

    carga = []
    for n in (1, 2, 4, 8):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(n) as ex:
            res = list(ex.map(lambda _: medir(url, token, "¿Cuánto cuesta un evento aquí?", img), range(40)))
        dur = time.perf_counter() - t0
        v = [m for m, r in res]; errores = sum(r.status_code != 200 for _, r in res)
        fila = {"clientes": n, "solicitudes": 40, "errores": errores, "rendimiento_rps": round(40 / dur, 2)} | resumen(v)
        carga.append(fila); print(fila)
    out["carga"] = carga

    # reevaluación del clasificador visual por la API
    if not a.imagenes:
        json.dump(out, open(BASE / "evidencias" / "desempeno.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return
    clases = json.loads((BASE / "modelos" / "clases.json").read_text())
    y_true, y_pred, conf = [], [], []
    for c in clases:
        for f in sorted((Path(a.imagenes) / c).glob("*")):
            r = requests.post(url + "/imagen", files={"imagen": (f.name, f.read_bytes(), "image/jpeg")},
                              headers={"X-API-Key": token}, timeout=60).json()
            y_true.append(c); y_pred.append(r["clase"]); conf.append(r["confianza_imagen"])
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    p, r_, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    out["vision_api"] = {"n": len(y_true), "accuracy": round(accuracy_score(y_true, y_pred), 4),
                         "precision_macro": round(p, 4), "recall_macro": round(r_, 4), "f1_macro": round(f1, 4),
                         "matriz": confusion_matrix(y_true, y_pred, labels=clases).tolist(),
                         "bajo_umbral_060": sum(c < 0.60 for c in conf)}
    print(out["vision_api"])
    json.dump(out, open(BASE / "evidencias" / "desempeno.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
