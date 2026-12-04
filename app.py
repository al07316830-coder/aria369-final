# -*- coding: utf-8 -*-
"""
ARIA 369 · Interfaz web (Streamlit)

La interfaz no carga modelos: envía texto, imagen y estado de la conversación a la API Flask
(POST /predecir) y muestra la respuesta del agente.

Conexión con la API
  1. Si en Secrets existe API_URL (p. ej. la URL de Cloudflare Tunnel) y responde /salud,
     se usa esa API remota.
  2. Si no está configurada o no responde, la app levanta la misma API Flask dentro de su
     contenedor (127.0.0.1) para que la URL pública siga funcionando. La barra lateral indica
     siempre qué modo está activo.
"""
import json
import os
import threading
import time
from pathlib import Path

import requests
import streamlit as st

BASE = Path(__file__).resolve().parent
PUERTO_LOCAL = 5055
MAX_MB = 4
TIMEOUT = 45

st.set_page_config(page_title="ARIA 369 · Artroom 369", page_icon="aria.png", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.aria-titulo {font-size: 2.1rem; font-weight: 700; color: #1F2A44; letter-spacing: .02em; margin-bottom: 0;}
.aria-sub {color: #6b6b6b; margin-top: .2rem;}
.aria-chip {display:inline-block; padding:.15rem .55rem; border-radius:999px; background:#F6EFE4; color:#7a5c2e;
            font-size:.8rem; margin-right:.3rem;}
.aria-aviso {font-size:.82rem; color:#555; border-left:3px solid #B08D57; padding:.3rem .7rem; background:#FAF7F2;}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------- conexión con la API
def _secreto(nombre, defecto=""):
    try:
        return st.secrets.get(nombre, os.environ.get(nombre, defecto))
    except Exception:
        return os.environ.get(nombre, defecto)


@st.cache_resource(show_spinner="Iniciando los modelos de ARIA (solo la primera vez, ≈30 s)…")
def _api_local():
    """Levanta la API Flask del repositorio en un hilo, dentro del mismo contenedor."""
    from werkzeug.serving import make_server
    import api
    os.environ.setdefault("API_TOKEN", _secreto("API_TOKEN"))
    api.inf.precargar()
    servidor = make_server("127.0.0.1", PUERTO_LOCAL, api.app, threaded=True)
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{PUERTO_LOCAL}"


@st.cache_data(ttl=60, show_spinner=False)
def _resolver_api():
    url = _secreto("API_URL").rstrip("/")
    if url:
        try:
            t0 = time.perf_counter()
            r = requests.get(url + "/salud", timeout=5)
            if r.ok and r.json().get("estado") == "ok":
                return {"url": url, "modo": "API remota (Cloudflare Tunnel)",
                        "latencia_ms": round((time.perf_counter() - t0) * 1000)}
        except (requests.RequestException, ValueError):
            pass
        return {"url": None, "modo": "remota no disponible", "latencia_ms": None}
    return {"url": None, "modo": "sin API remota configurada", "latencia_ms": None}


def api_activa():
    info = dict(_resolver_api())
    if info["url"] is None:
        info["url"] = _api_local()
        info["modo"] = "API local de respaldo" + (" (la remota no respondió)" if "no disponible" in info["modo"] else "")
    return info


def llamar_api(url, texto, imagen, estado):
    archivos = {"imagen": (imagen["nombre"], imagen["datos"], imagen["tipo"])} if imagen else None
    r = requests.post(url + "/predecir", data={"texto": texto, "estado": json.dumps(estado)}, files=archivos,
                      headers={"X-API-Key": _secreto("API_TOKEN")}, timeout=TIMEOUT)
    try:
        cuerpo = r.json()
    except ValueError:
        cuerpo = {"error": "La API respondió en un formato inesperado."}
    return r.status_code, cuerpo


# --------------------------------------------------------------------- estado de la sesión
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []
    st.session_state.estado = None
    st.session_state.clave_archivo = 0


def reiniciar():
    st.session_state.mensajes = []
    st.session_state.estado = None
    st.session_state.clave_archivo += 1


# --------------------------------------------------------------------- barra lateral
with st.sidebar:
    st.markdown("### Estado del servicio")
    try:
        info = api_activa()
        st.success(f"Conectado · {info['modo']}")
        if info.get("latencia_ms") is not None:
            st.caption(f"Latencia de /salud: {info['latencia_ms']} ms")
    except Exception:
        info = None
        st.error("El servicio de inferencia no está disponible en este momento.")

    st.markdown("### Tu solicitud")
    est = st.session_state.estado or {}
    brief = est.get("brief", {})
    st.markdown(f"**Servicio:** {', '.join(est.get('servicios', [])) or '—'}")
    st.markdown(f"**Fecha:** {'registrada' if brief.get('fecha') else '—'}  \n**Contacto:** {'registrado' if brief.get('contacto') else '—'}")
    st.button("Nueva conversación", on_click=reiniciar, use_container_width=True)

    with st.expander("Cómo decide ARIA"):
        from agente import REGLAS
        st.table([{"Regla": r[0], "Capa": r[1], "Condición": r[2], "Acción": r[3]} for r in REGLAS])
    st.markdown('<div class="aria-aviso"><b>Privacidad.</b> Las fotos se analizan en memoria y no se guardan. '
                'Los registros técnicos no contienen tus mensajes, imágenes ni correo.</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------- encabezado
_c_logo, _c_tit = st.columns([1, 9], vertical_alignment="center")
with _c_logo:
    st.image("aria.png", width=78)
with _c_tit:
    st.markdown('<p class="aria-titulo">ARIA 369</p>', unsafe_allow_html=True)
st.markdown('<p class="aria-sub">Asistente de orientación de <b>Artroom 369</b> · Escríbeme lo que necesitas o comparte '
            'una foto de tu logotipo, tienda, auditorio u oficina.</p>', unsafe_allow_html=True)
st.markdown("".join(f'<span class="aria-chip">{s}</span>' for s in
                    ["Corporate & Industrial Communications", "Branding", "Brand Visual Strategy & Creative Direction",
                     "Content & Audiovisual Production", "Events", "Print & POP"]), unsafe_allow_html=True)
st.caption("ARIA es un asistente con inteligencia artificial: orienta y registra tu solicitud; un consultor de "
           "Artroom 369 confirma alcance, tiempos y costos.")

# --------------------------------------------------------------------- historial
for m in st.session_state.mensajes:
    with st.chat_message(m["rol"], avatar=":material/person:" if m["rol"] == "user" else "aria.png"):
        if m.get("imagen"):
            try:
                st.image(m["imagen"], width=260)
            except Exception:
                st.caption("(archivo adjunto que no se pudo mostrar)")
        if m.get("texto"):
            st.markdown(m["texto"])
        if m.get("detalle"):
            d = m["detalle"]
            with st.expander("Cómo decidió ARIA"):
                c1, c2, c3 = st.columns(3)
                if d.get("intencion"):
                    c1.metric("Intención", d["intencion"], f"{d.get('confianza_texto', 0):.0%} · {d.get('fuente')}",
                              delta_color="off")
                if d.get("clase"):
                    c2.metric("Imagen", d["clase"], f"{d.get('confianza_imagen', 0):.0%} de confianza", delta_color="off")
                c3.metric("Regla aplicada", d.get("decision", "—"), f"{d.get('ms', 0):.0f} ms", delta_color="off")
                for p in d.get("traza", []):
                    st.markdown(f"- `{p['capa']}` {p['paso']}")

# --------------------------------------------------------------------- entrada
sugerencias = ["¿Qué servicios ofrecen?", "Quiero renovar mi logotipo", "¿Cuánto cuesta un evento corporativo?"]
cols = st.columns(len(sugerencias))
sugerida = next((s for c, s in zip(cols, sugerencias) if c.button(s, use_container_width=True)), None)

archivo = st.file_uploader("Adjunta una foto (opcional) · JPG, PNG o WEBP, máximo 4 MB",
                           type=["jpg", "jpeg", "png", "webp"], key=f"archivo_{st.session_state.clave_archivo}")
solo_imagen = st.button("Enviar solo la imagen", disabled=archivo is None)
texto = st.chat_input("Escribe tu mensaje…") or sugerida or ("" if solo_imagen else None)

if texto is not None:
    imagen = None
    if archivo is not None:
        if archivo.size > MAX_MB * 1024 * 1024:
            st.warning(f"La imagen pesa más de {MAX_MB} MB. Usa una versión más ligera.")
            st.stop()
        imagen = {"nombre": archivo.name, "datos": archivo.getvalue(), "tipo": archivo.type}
    if not texto.strip() and imagen is None:
        st.warning("Escribe una consulta o adjunta una foto.")
        st.stop()
    if info is None:
        st.error("No fue posible procesar tu solicitud: el servicio no está disponible. Intenta en unos minutos.")
        st.stop()

    st.session_state.mensajes.append({"rol": "user", "texto": texto, "imagen": imagen["datos"] if imagen else None})
    t0 = time.perf_counter()
    try:
        with st.spinner("ARIA está analizando…"):
            codigo, d = llamar_api(info["url"], texto, imagen, st.session_state.estado)
    except requests.Timeout:
        codigo, d = 504, {"error": "El servicio tardó demasiado en responder. Intenta de nuevo."}
    except requests.RequestException:
        _resolver_api.clear()
        codigo, d = 503, {"error": "Se perdió la conexión con el servicio. Vuelve a enviar tu mensaje."}
    ms = (time.perf_counter() - t0) * 1000

    if codigo == 200 or (codigo == 400 and "respuesta" in d):
        st.session_state.estado = d.get("estado", st.session_state.estado)
        st.session_state.mensajes.append({"rol": "assistant", "texto": d["respuesta"], "detalle": d | {"ms": ms}})
    else:
        aviso = {401: "La aplicación no está autorizada para usar la API (revisa API_TOKEN).",
                 413: "La imagen es demasiado grande.", 429: "Demasiadas solicitudes seguidas. Espera un minuto."}
        st.session_state.mensajes.append({"rol": "assistant",
                                          "texto": f"⚠️ {aviso.get(codigo, d.get('error', 'No fue posible procesar la solicitud.'))}"})
    st.session_state.clave_archivo += 1
    st.rerun()
