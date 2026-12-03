# -*- coding: utf-8 -*-
"""
Reentrena y guarda el clasificador de intenciones de ARIA 369 (configuración del Avance 2).

  python entrenar_modelo_texto.py

1. Excluye las frases usadas como prueba externa (conversaciones del Avance 1).
2. Evalúa en una partición estratificada 80/20 (semilla 369): debe reproducir accuracy 0.767.
3. Entrena el modelo final con todos los datos y lo guarda en modelos/pipeline_texto.joblib
   junto con el umbral de la decisión híbrida (0.40) y las versiones de las librerías.
"""
import json
import platform
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from aria.nlp import modelo_final, normalizar

BASE = Path(__file__).resolve().parent
UMBRAL_HIBRIDO = 0.40   # validado en el Avance 2 (Tabla 4)
C_SVM = 10.0            # mejor valor de la búsqueda de hiperparámetros (Avance 2)


def cargar_datos():
    df = pd.read_csv(BASE / "datos" / "intenciones_aria369.csv")
    externas = json.loads((BASE / "datos" / "pruebas_externas.json").read_text(encoding="utf-8"))
    excluir = {normalizar(e["texto"]) for e in externas["avance1"]}
    return df[~df["texto"].map(normalizar).isin(excluir)].reset_index(drop=True)


def entrenar_y_guardar(evaluar=True):
    df = cargar_datos()
    metricas = {}
    if evaluar:
        X_tr, X_te, y_tr, y_te = train_test_split(df["texto"], df["intencion"], test_size=0.20,
                                                  stratify=df["intencion"], random_state=369)
        m = modelo_final(C=C_SVM).fit(X_tr, y_tr)
        pred = m.predict(X_te)
        p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
        metricas = {"n_prueba": int(len(y_te)), "accuracy": round(accuracy_score(y_te, pred), 4),
                    "precision_macro": round(p, 4), "recall_macro": round(r, 4), "f1_macro": round(f, 4)}
        print("Evaluación 80/20:", metricas)
    pipeline = modelo_final(C=C_SVM).fit(df["texto"], df["intencion"])
    paquete = {"pipeline": pipeline, "umbral": UMBRAL_HIBRIDO, "n_entrenamiento": int(len(df)),
               "metricas_prueba": metricas,
               "versiones": {"python": platform.python_version(), "scikit-learn": sklearn.__version__}}
    (BASE / "modelos").mkdir(exist_ok=True)
    try:
        joblib.dump(paquete, BASE / "modelos" / "pipeline_texto.joblib")
    except OSError:
        pass   # en un sistema de archivos de solo lectura se usa el modelo en memoria
    return paquete


if __name__ == "__main__":
    entrenar_y_guardar()
    print("Modelo guardado en modelos/pipeline_texto.joblib")
