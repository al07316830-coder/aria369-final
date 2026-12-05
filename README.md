# ARIA 369 · Asistente multimodal de Artroom 369

Aplicación web que orienta a los prospectos de **Artroom 369 Worldwide** (consultoría boutique de comunicación) a partir de un mensaje de texto, una fotografía o ambos. Un agente inteligente coordina un clasificador de intenciones (PLN) y un clasificador de imágenes (CNN), interpreta los resultados como líneas de servicio y completa el brief mínimo para un consultor.

**Proyecto Final · MBIA2602 · Maestría en Inteligencia Artificial · Universidad Tecmilenio**
Autora: Valeria Giselle Uribe Pérez · Profesor: Erick Ángel Arriaga Hurtado

| Recurso | Enlace |
|---|---|
| Aplicación pública (Streamlit Community Cloud) | https://aria369-artroom369.streamlit.app |
| Video de demostración | https://youtu.be/7J8eRPM8Gik |
| Repositorio de avances anteriores | https://github.com/al07316830-coder/aria369-chatbot |

## Arquitectura

```
Usuario → app.py (Streamlit Cloud) ──HTTPS + X-API-Key──► Cloudflare Tunnel ──► api.py (Flask/waitress, Colab)
                │                                                                   │
                └── si el túnel no responde: API local de respaldo (mismo api.py) ───┤
                                                                                    ▼
                                                    agente.py (agente híbrido: reactivo + deliberativo)
                                                         ├─ inferencia.predecir_texto  → TF-IDF + SVM (+ reglas Avance 1)
                                                         └─ inferencia.predecir_imagen → EfficientNetB0 (transfer learning)
```

| Archivo | Función |
|---|---|
| `app.py` | Interfaz Streamlit: chat, carga de imagen, validación, traza de decisión, estado del servicio |
| `api.py` | API REST Flask: `/salud`, `/metricas`, `/predecir`, `/texto`, `/imagen`; autenticación, límites y registro |
| `agente.py` | Agente híbrido: reglas reactivas R1–R5, alternativas deliberativas D1–D6, planificación del brief P1 |
| `inferencia.py` | Carga de modelos y funciones de inferencia; validación de imágenes |
| `aria/nlp.py` | Preprocesamiento NLTK (normalización, tokenización, stopwords, stemming) y modelos TF-IDF |
| `aria/reglas.py` | Chatbot de reglas del Avance 1 (respaldo del clasificador) |
| `aria/conocimiento.py` | Servicios aprobados, respuestas, significado de cada clase visual |
| `entrenar_modelo_texto.py` | Reentrena y guarda `modelos/pipeline_texto.joblib` |
| `modelos/` | `pipeline_texto.joblib`, `clasificador_imagenes.keras`, `clases.json` |
| `datos/` | Conjunto de 875 frases etiquetadas y pruebas externas |
| `tests/` | 20 pruebas automáticas (pytest) |
| `evaluacion/` | Pruebas funcionales, métricas del chatbot, desempeño y escalabilidad |
| `evidencias/` | Resultados de pruebas, métricas y capturas |
| `colab/ARIA369_API_Cloudflare.ipynb` | Publica la API en Colab con Cloudflare Tunnel |

## Ejecución local

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
export API_TOKEN="tu-clave"                              # Windows: $env:API_TOKEN = "tu-clave"
python api.py                                            # Terminal 1 · API en http://127.0.0.1:5000
streamlit run app.py                                     # Terminal 2 · interfaz en http://localhost:8501
```

Para que la interfaz use la API de la terminal 1, crea `.streamlit/secrets.toml` a partir de `secrets.toml.example` con `API_URL = "http://127.0.0.1:5000"`. Sin ese archivo, la app levanta su propia API de respaldo.

Prueba aislada de la API:
```bash
curl http://127.0.0.1:5000/salud
curl -H "X-API-Key: tu-clave" -F "texto=Quiero renovar mi logotipo" http://127.0.0.1:5000/predecir
curl -H "X-API-Key: tu-clave" -F "texto=¿Cuánto cuesta un evento aquí?" -F "imagen=@ejemplos/espacio_evento.jpg" http://127.0.0.1:5000/predecir
```

## Despliegue

1. **API:** abre `colab/ARIA369_API_Cloudflare.ipynb` en Google Colab y ejecuta las celdas. Imprime la URL `https://…trycloudflare.com`.
2. **Interfaz:** en share.streamlit.io crea una app desde este repositorio (`main`, `app.py`, Python 3.12). En *Settings → Secrets* agrega `API_URL` y `API_TOKEN`.
3. La barra lateral de la app muestra si está conectada a la API remota o a la de respaldo.

## Pruebas y evaluación

```bash
pytest -q                                   # 20 pruebas automáticas
python evaluacion/pruebas_funcionales.py    # matriz P01–P12 por HTTP
python evaluacion/metricas_chatbot.py       # tasa de respuestas adecuadas (30 consultas nuevas)
python evaluacion/desempeno.py              # latencia y carga concurrente
```

## Privacidad

Las imágenes y los mensajes se procesan en memoria y no se guardan. `logs/api.jsonl` registra solo fecha, ruta, código HTTP, duración, tipo de error y regla del agente. No se suben secretos al repositorio (`.gitignore`).

## Créditos de datos

- MIT Indoor 67 (Quattoni y Torralba, 2009): fotografías de espacios interiores.
- gilbarbara/logos (licencia CC0): logotipos en SVG.
