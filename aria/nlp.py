# -*- coding: utf-8 -*-
"""
ARIA 369 · Módulo de PLN (versión final)
Preprocesamiento de texto con NLTK + representación TF-IDF + clasificador de intenciones.

Preprocesamiento (4 técnicas que pide el avance):
  1. Normalización      -> minúsculas, sin acentos, sin signos ni números.
  2. Tokenización       -> nltk.word_tokenize (modelo punkt en español).
  3. Stopwords          -> lista de NLTK en español, conservando palabras con carga
                           de intención (no, sí, cómo, cuándo, cuánto, dónde, quién).
  4. Stemming           -> SnowballStemmer("spanish") de NLTK.

Representación: TF-IDF de unigramas y bigramas de raíces (+ n-gramas de caracteres
para tolerar errores de escritura). Clasificador: SVM lineal (LinearSVC), comparado
contra Naive Bayes multinomial.
"""
import re
import unicodedata

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer


def preparar_nltk():
    for recurso, ruta in [("punkt", "tokenizers/punkt"),
                          ("punkt_tab", "tokenizers/punkt_tab"),
                          ("stopwords", "corpora/stopwords")]:
        try:
            nltk.data.find(ruta)
        except LookupError:
            nltk.download(recurso, quiet=True)


preparar_nltk()

_STEMMER = SnowballStemmer("spanish")
# Palabras que NLTK considera vacías pero que aquí cambian la intención
_CONSERVAR = {"no", "si", "como", "cuando", "cuanto", "donde", "quien"}


def normalizar(texto: str) -> str:
    """Técnica 1 · Normalización: minúsculas, sin acentos, solo letras y espacios."""
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    texto = texto.replace("ñ", "n")
    texto = re.sub(r"[^a-z\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


_STOP = {normalizar(p) for p in stopwords.words("spanish")} - _CONSERVAR


def tokenizar(texto_normalizado: str) -> list:
    """Técnica 2 · Tokenización con NLTK."""
    return word_tokenize(texto_normalizado, language="spanish")


def quitar_stopwords(tokens: list) -> list:
    """Técnica 3 · Eliminación de stopwords (lista de NLTK en español)."""
    return [t for t in tokens if t not in _STOP]


def stemizar(tokens: list) -> list:
    """Técnica 4 · Stemming con SnowballStemmer de NLTK."""
    return [_STEMMER.stem(t) for t in tokens]


def preprocesar(texto: str) -> list:
    """Cadena completa: normalización -> tokenización -> stopwords -> stemming."""
    tokens = stemizar(quitar_stopwords(tokenizar(normalizar(texto))))
    return tokens if tokens else ["<vacio>"]


def preprocesar_texto(texto: str) -> str:
    """Versión en cadena (raíces separadas por espacio) para el vectorizador."""
    return " ".join(preprocesar(texto))


def traza(texto: str) -> dict:
    """Muestra cada paso del preprocesamiento (para evidencias)."""
    n = normalizar(texto)
    t = tokenizar(n)
    s = quitar_stopwords(t)
    return {"original": texto, "normalizado": n, "tokens": t,
            "sin_stopwords": s, "raices": stemizar(s)}


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV


def _vect_palabras(tipo="tfidf"):
    Clase = TfidfVectorizer if tipo == "tfidf" else CountVectorizer
    kw = dict(tokenizer=preprocesar, preprocessor=None, lowercase=False,
              token_pattern=None, ngram_range=(1, 2), min_df=1)
    if tipo == "tfidf":
        kw["sublinear_tf"] = True
    return Clase(**kw)


def _vect_caracteres():
    # n-gramas de caracteres sobre el texto normalizado: toleran errores de dedo
    return TfidfVectorizer(preprocessor=normalizar, analyzer="char_wb",
                           ngram_range=(2, 4), sublinear_tf=True, min_df=1)


def modelos_candidatos():
    """Configuraciones que se comparan con validación cruzada."""
    return {
        "BoW + Naive Bayes": Pipeline([
            ("vec", _vect_palabras("bow")), ("clf", MultinomialNB(alpha=0.3))]),
        "TF-IDF + Naive Bayes": Pipeline([
            ("vec", _vect_palabras("tfidf")), ("clf", MultinomialNB(alpha=0.1))]),
        "TF-IDF + SVM": Pipeline([
            ("vec", _vect_palabras("tfidf")), ("clf", LinearSVC(C=1.0))]),
        "TF-IDF palabras+caracteres + SVM": Pipeline([
            ("vec", FeatureUnion([("pal", _vect_palabras("tfidf")),
                                  ("car", _vect_caracteres())])),
            ("clf", LinearSVC(C=1.0))]),
    }


def modelo_final(C=10.0):
    """SVM calibrado: además de la intención, entrega una probabilidad para
    decidir cuándo la consulta está fuera de dominio (respuesta por defecto)."""
    return Pipeline([
        ("vec", FeatureUnion([("pal", _vect_palabras("tfidf")),
                              ("car", _vect_caracteres())])),
        ("clf", CalibratedClassifierCV(LinearSVC(C=C), cv=5)),
    ])
