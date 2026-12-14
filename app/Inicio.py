"""Punto de entrada de la app: define la navegación y la página de inicio."""
import json
import os
from pathlib import Path

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
API_URL = os.environ.get("APS_API_URL", "http://localhost:3000")

st.set_page_config(page_title="APS Failure at Scania Trucks", layout="wide")


def miles(v):
    """10450 -> '10.450'."""
    return f"{v:,}".replace(",", ".")


def portada():
    st.title("APS Failure at Scania Trucks")
    st.write(
        "El sistema de presión de aire (APS) de los camiones Scania falla de vez en cuando. "
        "Mandar un camión al taller cuesta **10** si no tenía fallo y no mandarlo cuesta **500** si lo tenía. "
        "Esta aplicación recorre el proceso completo: de los datos a la decisión de taller y a la API que la sirve."
    )

    # Resultado final, leído del fichero que guarda el notebook de decisión
    ruta = ROOT / "models" / "modelo_lgbm.json"
    if ruta.exists():
        meta = json.loads(ruta.read_text(encoding="utf-8"))
        t = meta.get("metricas_test")
        if t:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Coste en test con el modelo", miles(t["coste"]))
            c2.metric("Coste sin modelo", "187.500")
            c3.metric("Fallos detectados", f"{t['tp']} de {t['tp'] + t['fn']}")
            c4.metric("Umbral de decisión", f"{meta['umbral']:.4f}".replace(".", ","))

    st.header("Recorrido")
    pasos = [
        ("pages/1_Datos.py", "Datos", "Qué contienen los ficheros y cuántos valores faltan."),
        ("pages/2_Exploracion.py", "Exploración", "Cómo se distinguen los camiones con y sin fallo."),
        ("pages/3_Caracteristicas.py", "Características", "Preparación de las variables y análisis de su utilidad."),
        ("pages/4_Entrenar_y_comparar.py", "Entrenar y comparar", "Modelos candidatos y publicación del elegido."),
        ("pages/5_Coste_y_umbral.py", "Coste y umbral", "A partir de qué probabilidad se manda un camión al taller."),
        ("pages/6_Prediccion.py", "Predicción", "Decisión y explicación para un camión, mediante la API."),
    ]
    for i, (ruta_pagina, nombre, texto) in enumerate(pasos, start=1):
        a, b = st.columns([1, 3])
        a.page_link(ruta_pagina, label=f"{i}. {nombre}")
        b.write(texto)

    st.header("Estado de la API")
    try:
        v = requests.post(f"{API_URL}/version", json={}, timeout=2).json()
        umbral = f"{v['umbral']:.4f}".replace(".", ",")
        st.success(f"La API responde en {API_URL}: modelo {v['version']}, umbral {umbral}.")
    except requests.RequestException:
        st.warning(f"La API no responde en {API_URL}. La página Predicción la necesita; el resto funciona sin ella.")
        st.code("python bentoml/save_model.py    # solo la primera vez\ncd bentoml && bentoml serve service:APS", language="bash")


navegacion = st.navigation({
    "": [st.Page(portada, title="Inicio", icon=":material/home:", default=True)],
    "Datos y modelo": [
        st.Page("pages/1_Datos.py", title="Datos", icon=":material/database:"),
        st.Page("pages/2_Exploracion.py", title="Exploración", icon=":material/search:"),
        st.Page("pages/3_Caracteristicas.py", title="Características", icon=":material/tune:"),
        st.Page("pages/4_Entrenar_y_comparar.py", title="Entrenar y comparar", icon=":material/model_training:"),
    ],
    "Decisión y despliegue": [
        st.Page("pages/5_Coste_y_umbral.py", title="Coste y umbral", icon=":material/paid:"),
        st.Page("pages/6_Prediccion.py", title="Predicción", icon=":material/local_shipping:"),
    ],
})
navegacion.run()
