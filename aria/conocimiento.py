# -*- coding: utf-8 -*-
"""
Conocimiento del negocio que usa el agente de ARIA 369.

- Respuestas de las intenciones agregadas en el Avance 2.
- Significado de cada clase visual para Artroom 369 (o su marca hermana Atenea 369).
- Léxico para detectar qué tipo de espacio o pieza menciona el usuario en su texto,
  y así comprobar si coincide con lo que muestra la imagen.
"""
from aria.reglas import INTENCIONES, BASE_CONOCIMIENTO
from aria.nlp import normalizar

SERVICIOS = list(BASE_CONOCIMIENTO["servicios"].keys())   # 6 líneas aprobadas

RESPUESTAS_NUEVAS = {
    "compartir_imagen": "Claro. Adjunta la imagen con el botón de la izquierda y te digo qué identifico y cómo podemos ayudarte.",
    "fuera_de_dominio": ("Esa consulta queda fuera de lo que atiende Artroom 369. Puedo orientarte sobre servicios, "
                         "proceso de trabajo, cotizaciones, tiempos, experiencia o contacto con un consultor."),
}

# Intención -> línea de servicio aprobada (para registrar el interés del prospecto)
SERVICIO_DE_INTENCION = {
    "comunicacion_corporativa": "Corporate & Industrial Communications",
    "branding": "Branding",
    "estrategia_visual": "Brand Visual Strategy & Creative Direction",
    "contenido_audiovisual": "Content & Audiovisual Production",
    "eventos": "Events",
    "impresos_pop": "Print & POP",
    "interiorismo_atenea": "Atenea 369 (diseño de interiores)",
}

CLASES_VISUALES = ["espacio_evento", "logotipo", "oficina", "punto_de_venta"]   # orden de entrenamiento

SIGNIFICADO_VISUAL = {
    "logotipo": {"servicio": "Branding", "nombre": "un logotipo",
                 "siguiente": "¿Buscas renovarlo, crear una marca nueva o construir un manual de marca a partir de él?"},
    "punto_de_venta": {"servicio": "Print & POP", "nombre": "un punto de venta",
                       "siguiente": "¿Necesitas displays, exhibidores, señalización o empaque para ese espacio?"},
    "espacio_evento": {"servicio": "Events", "nombre": "un espacio para eventos (auditorio, sala o escenario)",
                       "siguiente": "¿Qué tipo de evento planeas, para qué fecha y cuántos asistentes?"},
    "oficina": {"servicio": "Atenea 369 (diseño de interiores)", "nombre": "un espacio de oficina",
                "siguiente": ("El diseño de espacios lo atiende nuestra marca hermana Atenea 369. "
                              "¿Quieres que canalice tu solicitud con su equipo?")},
}

# Palabras con las que el usuario describe lo que comparte (texto normalizado, sin acentos)
LEXICO_VISUAL = {
    "punto_de_venta": ["tienda", "local", "sucursal", "aparador", "anaquel", "punto de venta", "boutique",
                       "joyeria", "zapateria", "farmacia", "supermercado", "autoservicio", "mostrador"],
    "oficina": ["oficina", "sala de juntas", "corporativo", "recepcion", "escritorios", "piso corporativo",
                "area de trabajo", "coworking"],
    "espacio_evento": ["auditorio", "escenario", "salon", "foro", "teatro", "sala de conciertos",
                       "lugar del evento", "sede del evento", "recinto"],
    "logotipo": ["logo", "logotipo", "isotipo", "imagotipo", "marca actual", "mi marca"],
}

# Datos mínimos del brief (Avance 1) que el agente busca completar
DATOS_BRIEF = ["servicio", "objetivo", "fecha", "contacto"]
PREGUNTAS_BRIEF = {
    "servicio": "¿Qué línea de servicio te interesa? Puedo orientarte si me cuentas tu necesidad o me compartes una foto.",
    "objetivo": "¿Cuál es el objetivo principal del proyecto?",
    "fecha": "¿Para qué fecha lo necesitas?",
    "contacto": "Para que un consultor dé seguimiento, compárteme tu correo electrónico.",
}


def respuesta_de_intencion(intencion: str) -> str:
    if intencion in RESPUESTAS_NUEVAS:
        return RESPUESTAS_NUEVAS[intencion]
    return INTENCIONES[intencion]["respuestas"][0]


def accion_de_intencion(intencion: str):
    return INTENCIONES.get(intencion, {}).get("accion")


def clase_mencionada(texto: str):
    """Devuelve la clase visual que el texto menciona explícitamente, o None."""
    t = f" {normalizar(texto or '')} "
    encontradas = [c for c, palabras in LEXICO_VISUAL.items() if any(f" {p} " in t for p in palabras)]
    return encontradas[0] if len(encontradas) == 1 else None
