# -*- coding: utf-8 -*-
"""
Métrica del chatbot: tasa de respuestas adecuadas en 30 consultas nuevas e independientes.

Criterio de respuesta adecuada (definido antes de ejecutar):
  - Consultas del dominio: la intención final que usa el agente es una de las aceptables
    para la consulta y, por tanto, la respuesta corresponde a lo que pidió el prospecto.
  - Consultas fuera del dominio: el agente no las atiende como si fueran del negocio
    (intención fuera_de_dominio o escalamiento a humano).
Ninguna de estas frases está en el conjunto de entrenamiento (se verifica al ejecutar).

  python evaluacion/metricas_chatbot.py   ->  evidencias/metricas_chatbot.json
"""
import json
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from agente import AgenteARIA, estado_inicial   # noqa: E402
from aria.nlp import normalizar                  # noqa: E402

CONSULTAS = [
    # (consulta, intenciones aceptables)
    ("Buenas tardes, ¿con quién tengo el gusto?", {"saludo"}),
    ("Necesitamos rediseñar el logotipo de nuestra marca de café", {"branding"}),
    ("Buscamos agencia para el congreso nacional de ventas", {"eventos"}),
    ("¿Pueden hacer una campaña para que los operarios usen su equipo de protección?", {"comunicacion_corporativa"}),
    ("Requerimos fotos y video de la nueva planta en Querétaro", {"contenido_audiovisual"}),
    ("Queremos exhibidores para lanzar un producto en tiendas de conveniencia", {"impresos_pop"}),
    ("Nuestras redes, folletos y stand se ven como de marcas distintas", {"estrategia_visual"}),
    ("¿Qué incluye el servicio de branding y cómo es el proceso?", {"proceso_brief", "branding"}),
    ("¿Me pasan una cotización para un video de dos minutos?", {"cotizacion"}),
    ("¿Cuántas semanas necesitan para organizar una convención?", {"tiempos"}),
    ("¿Ya han trabajado con empresas de tecnología?", {"experiencia_clientes"}),
    ("Prefiero que un asesor me marque por teléfono", {"contacto_agenda"}),
    ("¿Ustedes gestionan entrevistas con periodistas?", {"servicio_no_ofrecido"}),
    ("Necesitamos acomodar mejor los escritorios del piso de ventas", {"interiorismo_atenea"}),
    ("Les envío la foto de nuestra recepción", {"compartir_imagen"}),
    ("¿Qué tipo de proyectos hace Artroom?", {"servicios_general"}),
    ("Muchas gracias por la orientación", {"agradecimiento"}),
    ("Perfecto, eso es todo por hoy", {"despedida", "agradecimiento"}),
    ("Va, me parece bien", {"afirmacion"}),
    ("Queremos un manual de identidad para todas nuestras sucursales", {"branding", "estrategia_visual"}),
    ("Hagan el material impreso para la convención de distribuidores", {"impresos_pop", "eventos"}),
    ("Necesito un spot de 30 segundos para el lanzamiento", {"contenido_audiovisual"}),
    ("¿Hacen activaciones con promotoras en supermercados?", {"servicio_no_ofrecido"}),
    ("¿En cuánto me sale el diseño de un empaque?", {"cotizacion"}),
    # fuera del dominio
    ("¿Me recomiendas una aseguradora para mi coche?", {"fuera_de_dominio"}),
    ("¿A cómo está el kilo de tortilla?", {"fuera_de_dominio"}),
    ("Ayúdame a escribir mi tesis de biología", {"fuera_de_dominio"}),
    ("¿Venden impresoras láser?", {"fuera_de_dominio"}),
    ("¿Cuál es el horario del metro?", {"fuera_de_dominio"}),
    ("Quiero contratar un plan de celular", {"fuera_de_dominio"}),
]


def evaluar():
    entrenamiento = {normalizar(t) for t in pd.read_csv(BASE / "datos" / "intenciones_aria369.csv")["texto"]}
    repetidas = [c for c, _ in CONSULTAS if normalizar(c) in entrenamiento]
    assert not repetidas, f"Consultas presentes en el entrenamiento: {repetidas}"
    agente, filas = AgenteARIA(), []
    for consulta, aceptables in CONSULTAS:
        r = agente.procesar(consulta, None, estado_inicial())
        final = "fuera_de_dominio" if r["decision"] == "D6" else r.get("intencion")
        filas.append({"consulta": consulta, "esperada": " / ".join(sorted(aceptables)), "obtenida": final,
                      "fuente": r.get("fuente"), "confianza": r.get("confianza_texto"),
                      "adecuada": final in aceptables, "respuesta": r["respuesta"]})
    df = pd.DataFrame(filas)
    dominio = ~df["esperada"].eq("fuera_de_dominio")
    resumen = {"n": len(df), "adecuadas": int(df.adecuada.sum()), "tasa": round(df.adecuada.mean(), 3),
               "n_dominio": int(dominio.sum()), "tasa_dominio": round(df[dominio].adecuada.mean(), 3),
               "n_fuera": int((~dominio).sum()), "tasa_fuera": round(df[~dominio].adecuada.mean(), 3),
               "por_fuente": df.groupby("fuente").adecuada.agg(["count", "mean"]).round(3).to_dict("index")}
    (BASE / "evidencias").mkdir(exist_ok=True)
    json.dump({"criterio": __doc__.strip(), "resumen": resumen, "detalle": filas},
              open(BASE / "evidencias" / "metricas_chatbot.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return df, resumen


if __name__ == "__main__":
    df, resumen = evaluar()
    print(df[["consulta", "esperada", "obtenida", "fuente", "confianza", "adecuada"]].to_string(index=False))
    print(resumen)
