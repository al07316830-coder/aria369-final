# -*- coding: utf-8 -*-
"""
ARIA 369 · Agente inteligente híbrido

Capa reactiva (reglas inmediatas, se evalúan primero):
  R1  Sin entrada                        -> pedir texto o imagen
  R2  Imagen inválida                    -> rechazo controlado con la causa
  R3  Correo en el texto                 -> registrar contacto del prospecto (no se guarda en registros)
  R4  "Sí" después de ofrecer agenda     -> solicitud de contacto (contexto del Avance 1)
  R5  Servicio de inferencia caído       -> continuar con lo disponible e informarlo

Capa deliberativa (evalúa alternativas y planifica el siguiente paso):
  Objetivo: orientar al prospecto hacia la línea de servicio correcta y completar el brief
  mínimo (servicio, fecha, contacto) para entregarlo a un consultor.
  Creencias: estado de la conversación (servicios detectados, datos del brief, fallos seguidos).
  Alternativas: confirmar conflicto texto-imagen · confirmar por baja confianza visual ·
  interpretar imagen · combinar imagen + intención · responder intención · escalar a humano.
  Cada alternativa tiene una condición y una prioridad; el agente ejecuta la aplicable de
  mayor prioridad y después planifica el siguiente dato del brief que falta.
"""
import re
import time

import inferencia as inf
from aria.conocimiento import (SIGNIFICADO_VISUAL, SERVICIO_DE_INTENCION, PREGUNTAS_BRIEF,
                               respuesta_de_intencion, accion_de_intencion, clase_mencionada)

UMBRAL_IMAGEN = 0.60          # validado en el Avance 2: por debajo, el agente no afirma la clase
MAX_FALLOS_SEGUIDOS = 2       # turnos sin entender antes de ofrecer un consultor humano
PATRON_CORREO = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PATRON_FECHA = re.compile(r"\b(enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|"
                          r"diciembre|semana|semanas|mes|meses|dias|urgente|manana|lunes|martes|miercoles|"
                          r"jueves|viernes|\d{1,2}/\d{1,2})\b")
INTENCIONES_INFORMATIVAS = {"cotizacion", "tiempos", "proceso_brief", "experiencia_clientes", "contacto_agenda"}

REGLAS = [  # tabla documentada en el informe (se muestra también en la interfaz)
    ("R1", "reactiva", "No hay texto ni imagen", "Pedir una consulta o una foto"),
    ("R2", "reactiva", "La imagen no es válida (formato, tamaño o archivo dañado)", "Rechazo controlado con la causa"),
    ("R3", "reactiva", "El texto contiene un correo", "Registrar el contacto del prospecto"),
    ("R4", "reactiva", "«Sí» después de ofrecer agenda", "Tratar como solicitud de contacto"),
    ("R5", "reactiva", "Un servicio de inferencia no responde", "Continuar con lo disponible e informarlo"),
    ("D1", "deliberativa", f"El texto menciona un espacio distinto al que ve el modelo (confianza ≥ {UMBRAL_IMAGEN:.2f})", "Pedir confirmación antes de canalizar"),
    ("D2", "deliberativa", f"Confianza visual < {UMBRAL_IMAGEN:.2f}", "No afirmar; mostrar 2 opciones y ofrecer revisión humana"),
    ("D3", "deliberativa", "Imagen con confianza suficiente + intención informativa", "Combinar interpretación visual y respuesta"),
    ("D4", "deliberativa", "Imagen con confianza suficiente", "Interpretar la clase como línea de servicio"),
    ("D5", "deliberativa", "Solo texto", "Responder según la intención (SVM o reglas)"),
    ("D6", "deliberativa", f"{MAX_FALLOS_SEGUIDOS} turnos seguidos sin entender", "Ofrecer un consultor humano"),
    ("P1", "planificación", "Falta un dato del brief", "Preguntar el siguiente dato (servicio → fecha → contacto)"),
]


def estado_inicial():
    return {"turnos": 0, "accion_pendiente": None, "servicios": [],
            "brief": {"servicio": None, "fecha": False, "contacto": False}, "fallos_seguidos": 0}


def _enmascarar(correo):
    usuario, dominio = correo.split("@", 1)
    return usuario[:2] + "***@" + dominio


class AgenteARIA:
    def procesar(self, texto: str = "", imagen: bytes = None, estado: dict = None) -> dict:
        t0 = time.perf_counter()
        estado = estado or estado_inicial()
        texto = (texto or "").strip()
        traza, tiempos, r = [], {}, {"estado": estado}

        def paso(capa, descripcion):
            traza.append({"capa": capa, "paso": descripcion})

        # ---------------------------------------------------------- capa reactiva
        if not texto and not imagen:
            paso("reactiva", "R1 · sin entrada")
            return self._salida(r, "R1", "Escribe tu consulta o adjunta una foto de lo que quieres trabajar (logotipo, tienda, auditorio u oficina).", traza, tiempos, t0)

        estado["turnos"] += 1
        correo = PATRON_CORREO.search(texto)
        if correo:
            estado["brief"]["contacto"] = True
            estado["accion_pendiente"] = None
            paso("reactiva", f"R3 · correo detectado ({_enmascarar(correo.group())}); no se escribe en registros")
            texto = PATRON_CORREO.sub("", texto).strip(" ,.:;")
            if not texto and not imagen:
                return self._salida(r, "R3", self._cerrar_brief(estado, "Registré tu correo."), traza, tiempos, t0)

        # ---------------------------------------------------------- percepción (herramientas)
        if texto:
            ti = time.perf_counter()
            r.update(inf.predecir_texto(texto))
            tiempos["nlp_ms"] = round((time.perf_counter() - ti) * 1000, 1)
            paso("percepción", f"NLP → {r['intencion']} ({r['fuente']}, confianza {r['confianza_texto']:.2f})")
            if r["intencion"] == "afirmacion" and estado["accion_pendiente"] == "ofrecer_agenda":
                r["intencion"], r["fuente"] = "contacto_agenda", r["fuente"] + "+contexto"
                paso("reactiva", "R4 · «sí» tras ofrecer agenda → contacto_agenda")

        aviso_vision = None
        if imagen:
            ti = time.perf_counter()
            try:
                r.update(inf.predecir_imagen(imagen))
                tiempos["vision_ms"] = round((time.perf_counter() - ti) * 1000, 1)
                paso("percepción", f"Visión → {r['clase']} (confianza {r['confianza_imagen']:.2f}; 2.ª opción {r['segunda_clase']} {r['confianza_segunda']:.2f})")
            except inf.EntradaInvalida as e:
                paso("reactiva", f"R2 · imagen rechazada: {e}")
                return self._salida(r, "R2", f"No pude analizar la imagen: {e}", traza, tiempos, t0, error="imagen_invalida")
            except inf.ServicioNoDisponible:
                paso("reactiva", "R5 · servicio de visión no disponible; se continúa con el texto")
                aviso_vision = "En este momento no puedo analizar imágenes. "
                if not texto:
                    return self._salida(r, "R5", aviso_vision + "Por favor, describe por escrito lo que necesitas.", traza, tiempos, t0, error="vision_no_disponible")

        # ---------------------------------------------------------- capa deliberativa
        alternativas = self._evaluar_alternativas(texto, r, estado)
        for a in alternativas:
            paso("deliberativa", f"{a['regla']} · {a['nombre']}: {'aplica' if a['aplica'] else 'no aplica'} — {a['motivo']}")
        elegida = next(a for a in alternativas if a["aplica"])
        paso("deliberativa", f"Decisión: {elegida['regla']} ({elegida['nombre']})")
        respuesta = (aviso_vision or "") + elegida["respuesta"]()

        # ---------------------------------------------------------- planificación del brief
        respuesta = self._planificar(respuesta, elegida["regla"], texto, r, estado, paso)
        r["alternativas_agente"] = [{k: v for k, v in a.items() if k != "respuesta"} for a in alternativas]
        return self._salida(r, elegida["regla"], respuesta, traza, tiempos, t0)

    # ------------------------------------------------------------------ alternativas
    def _evaluar_alternativas(self, texto, r, estado):
        hay_img = "clase" in r
        mencion = clase_mencionada(texto) if texto else None
        conf_img = r.get("confianza_imagen", 0)
        intencion = r.get("intencion")
        sig = SIGNIFICADO_VISUAL.get(r.get("clase"), {})

        def conflicto():
            m = SIGNIFICADO_VISUAL[mencion]
            estado["accion_pendiente"] = "confirmar_clase"
            return (f"Mencionas {m['nombre']}, pero en la imagen identifico {sig['nombre']} "
                    f"(confianza {conf_img:.0%}). Para canalizarte bien, ¿me confirmas cuál es? "
                    f"Si es {m['nombre']}, lo atendemos en {m['servicio']}; si es {sig['nombre']}, en {sig['servicio']}.")

        def incierta():
            alt = SIGNIFICADO_VISUAL[r["segunda_clase"]]
            estado["accion_pendiente"] = "confirmar_clase"
            return (f"No estoy segura de lo que muestra la imagen: podría ser {sig['nombre']} ({conf_img:.0%}) "
                    f"o {alt['nombre']} ({r['confianza_segunda']:.0%}). ¿Me confirmas cuál es, me compartes otra foto "
                    f"o prefieres que la revise un consultor?")

        def interpretar(con_intencion=False):
            self._registrar_servicio(estado, sig["servicio"])
            estado["accion_pendiente"] = "ofrecer_agenda"
            base = (f"En la imagen identifico {sig['nombre']} (confianza {conf_img:.0%}). "
                    f"Eso corresponde a {sig['servicio']}.")
            if con_intencion:
                return base + " " + respuesta_de_intencion(intencion)
            return base + " " + sig["siguiente"]

        def responder():
            if intencion in SERVICIO_DE_INTENCION:
                self._registrar_servicio(estado, SERVICIO_DE_INTENCION[intencion])
            accion = accion_de_intencion(intencion)
            if intencion == "compartir_imagen":
                accion = "esperar_imagen"
            estado["accion_pendiente"] = accion
            return respuesta_de_intencion(intencion)

        def escalar():
            estado["fallos_seguidos"] = 0
            estado["accion_pendiente"] = "ofrecer_agenda"
            return ("No logré entender tu solicitud. Para no hacerte perder tiempo, puedo conectarte con un consultor "
                    "de Artroom 369: compárteme tu correo y te contactarán. También puedes escribirme tu necesidad "
                    "con otras palabras o enviarme una foto.")

        sin_entender = (not hay_img) and intencion == "fuera_de_dominio"
        estado["fallos_seguidos"] = estado["fallos_seguidos"] + 1 if sin_entender else 0

        return [
            {"regla": "D1", "nombre": "confirmar conflicto texto-imagen",
             "aplica": hay_img and mencion is not None and mencion != r["clase"] and conf_img >= UMBRAL_IMAGEN,
             "motivo": f"texto menciona {mencion or 'ningún espacio'}; imagen = {r.get('clase', '—')}", "respuesta": conflicto},
            {"regla": "D2", "nombre": "confirmar por baja confianza visual",
             "aplica": hay_img and conf_img < UMBRAL_IMAGEN,
             "motivo": f"confianza visual {conf_img:.2f} vs umbral {UMBRAL_IMAGEN:.2f}" if hay_img else "sin imagen", "respuesta": incierta},
            {"regla": "D3", "nombre": "combinar imagen + intención",
             "aplica": hay_img and intencion in INTENCIONES_INFORMATIVAS,
             "motivo": f"intención {intencion or '—'} {'es' if intencion in INTENCIONES_INFORMATIVAS else 'no es'} informativa",
             "respuesta": lambda: interpretar(True)},
            {"regla": "D4", "nombre": "interpretar imagen", "aplica": hay_img,
             "motivo": "imagen con confianza suficiente" if hay_img else "sin imagen", "respuesta": interpretar},
            {"regla": "D6", "nombre": "escalar a humano",
             "aplica": estado["fallos_seguidos"] >= MAX_FALLOS_SEGUIDOS,
             "motivo": f"{estado['fallos_seguidos']} turno(s) seguido(s) sin entender", "respuesta": escalar},
            {"regla": "D5", "nombre": "responder intención", "aplica": bool(intencion),
             "motivo": f"intención {intencion}", "respuesta": responder},
        ]

    # ------------------------------------------------------------------ planificación
    @staticmethod
    def _registrar_servicio(estado, servicio):
        if servicio not in estado["servicios"]:
            estado["servicios"].append(servicio)
        estado["brief"]["servicio"] = estado["servicios"][0]

    def _planificar(self, respuesta, regla, texto, r, estado, paso):
        fecha_nueva = False
        if texto and PATRON_FECHA.search(_normal(texto)) and not estado["brief"]["fecha"]:
            estado["brief"]["fecha"] = fecha_nueva = True
        b = estado["brief"]
        if fecha_nueva and b["servicio"] and r.get("intencion") == "tiempos":
            paso("planificación", "P1 · fecha registrada en el brief")
            respuesta = "Anoté la fecha de tu proyecto; el cronograma se confirma al revisar el brief."
        if regla in ("D1", "D2", "D6") or r.get("intencion") in ("despedida", "fuera_de_dominio", "compartir_imagen"):
            return respuesta
        ya_pregunta = respuesta.rstrip().endswith("?")      # una sola pregunta por turno
        if b["servicio"] and not b["fecha"] and not ya_pregunta and r.get("intencion") in ("cotizacion", "tiempos", "proceso_brief"):
            paso("planificación", "P1 · falta la fecha del proyecto")
            return respuesta + " " + PREGUNTAS_BRIEF["fecha"]
        if b["servicio"] and b["fecha"] and not b["contacto"] and not ya_pregunta and "correo" not in respuesta:
            paso("planificación", "P1 · falta el contacto")
            return respuesta + " " + PREGUNTAS_BRIEF["contacto"]
        if b["servicio"] and b["contacto"] and estado["accion_pendiente"] != "brief_entregado":
            return self._cerrar_brief(estado, respuesta)
        return respuesta

    @staticmethod
    def _cerrar_brief(estado, prefijo):
        b = estado["brief"]
        if b["servicio"]:
            estado["accion_pendiente"] = "brief_entregado"
            return (f"{prefijo} Tu solicitud queda registrada para {', '.join(estado['servicios'])}. "
                    "Un consultor de Artroom 369 te escribirá para agendar y levantar el brief.")
        estado["accion_pendiente"] = None
        return f"{prefijo} ¿Qué te gustaría trabajar con nosotros? Puedes contarme o compartirme una foto."

    @staticmethod
    def _salida(r, regla, respuesta, traza, tiempos, t0, error=None):
        tiempos["agente_total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        r.update({"decision": regla, "respuesta": respuesta, "traza": traza, "tiempos": tiempos})
        if error:
            r["error"] = error
        return r


def _normal(t):
    from aria.nlp import normalizar
    return normalizar(t)


def coordinar(texto, imagen=None, estado=None):
    """Punto de entrada que usa la API."""
    agente = AgenteARIA()
    if estado is None:
        estado = estado_inicial()
    resultado = agente.procesar(texto, imagen, estado)
    return resultado
