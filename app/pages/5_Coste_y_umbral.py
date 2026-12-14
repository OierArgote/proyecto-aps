# Página "Coste y umbral" (Persona C)
#
# Muestra cómo cambia el coste al mover el umbral de decisión. Usa las
# probabilidades fuera de partición que guarda el notebook de C
# (models/oof_lgbm.npz), así que no necesita los CSV ni reentrenar.

import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.cost import (COSTE_FN, COSTE_FP, COSTE_GANADOR, COSTE_SIN_MODELO, UMBRAL_REFERENCIA,
                      costes_por_umbral)
from src.models import calcular_metricas

AZUL = "#3984C6"     # sin fallo del APS
NARANJA = "#E69A43"  # fallo del APS
GRIS = "#9E9E9E"


def miles(v):
    """Número con punto de millar: 10450 -> 10.450."""
    return f"{v:,}".replace(",", ".")

st.title("Coste y umbral de decisión")
st.write(
    """
    El modelo da a cada camión una probabilidad de fallo del APS. El **umbral**
    decide a partir de qué probabilidad se manda al taller. Bajarlo detecta más
    fallos (menos FN, a 500 cada uno) pero obliga a revisar más camiones sanos
    (más FP, a 10 cada uno). Mueve el umbral y mira cómo cambia el coste.
    """
)

RUTA_OOF = ROOT / "models" / "oof_lgbm.npz"
RUTA_META = ROOT / "models" / "modelo_lgbm.json"
if not RUTA_OOF.exists():
    st.error("No se encuentra `models/oof_lgbm.npz`. Ejecuta antes "
             "`notebook/APS_Scania_C_decision.ipynb`.")
    st.stop()


@st.cache_data
def cargar():
    datos = np.load(RUTA_OOF)
    meta = json.loads(RUTA_META.read_text(encoding="utf-8"))
    return datos["y"], datos["proba"], meta


y, proba, meta = cargar()
u_elegido = float(meta["umbral"])
n, n_fallos = len(y), int(y.sum())

# Rejilla logarítmica: casi todo lo interesante pasa entre 0,001 y 0,1
opciones = sorted(
    {round(float(u), 4) for u in np.geomspace(0.001, 0.9, 150)} | {round(u_elegido, 4), UMBRAL_REFERENCIA, 0.5}
)
u = st.select_slider("Umbral", options=opciones, value=round(u_elegido, 4),
                     format_func=lambda v: f"{v:.4f}")

m = calcular_metricas(y, proba, u)
m_ref = calcular_metricas(y, proba, u_elegido)

c1, c2, c3, c4 = st.columns(4)
dif = m["coste"] - m_ref["coste"]
c1.metric("Coste", miles(m["coste"]),
          delta=f"{'+' if dif > 0 else '-'}{miles(abs(dif))} frente al umbral elegido" if dif else None,
          delta_color="inverse")
c2.metric("Camiones al taller", miles(m["tp"] + m["fp"]),
          help="Revisiones: fallos detectados (VP) + sanos revisados (FP)")
c3.metric("Fallos que se escapan", f"{m['fn']} de {n_fallos}")
c4.metric("Sensibilidad", f"{m['sensibilidad']:.1%}")

st.caption(
    f"Validación cruzada de 5 particiones sobre {miles(n)} camiones del entrenamiento "
    f"({miles(n_fallos)} con fallo del APS). No revisar ninguno costaría {miles(COSTE_FN * n_fallos)}. "
    f"Coste = {COSTE_FP} × FP + {COSTE_FN} × FN."
)

col_curva, col_cm = st.columns([3, 2])

with col_curva:
    st.subheader("Coste según el umbral")
    us, cs = costes_por_umbral(y, proba, np.geomspace(1e-4, 0.999, 2000))
    fig = go.Figure(go.Scatter(x=us, y=cs, mode="lines", line=dict(color=NARANJA, width=2),
                               name="Coste"))
    # Elegido (0,013) y teórico (0,02) están muy juntos: etiquetas a ambos lados
    for x, nombre, estilo, lado in [(u_elegido, f"Elegido {u_elegido:.3f}".replace(".", ","), "solid", "top left"),
                                    (UMBRAL_REFERENCIA, "Teórico 0,02", "dash", "top right"),
                                    (0.5, "Por defecto 0,5", "dot", "top right")]:
        fig.add_vline(x=x, line=dict(color=GRIS, dash=estilo),
                      annotation_text=nombre, annotation_position=lado)
    fig.add_trace(go.Scatter(x=[u], y=[m["coste"]], mode="markers", name="Umbral actual",
                             marker=dict(color=AZUL, size=12)))
    fig.update_layout(xaxis_type="log", xaxis_title="Umbral (escala logarítmica)",
                      yaxis_title="Coste", yaxis_range=[0, 150_000], height=400,
                      margin=dict(t=30), showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "La curva es plana entre 0,007 y 0,02: en esa zona el coste apenas cambia. "
        "Fuera de ella sube deprisa, sobre todo con umbrales altos, porque cada "
        "fallo que se escapa cuesta 500."
    )

with col_cm:
    st.subheader("Matriz de confusión")
    z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
    texto = [[f"VN<br>{miles(m['tn'])}", f"FP<br>{miles(m['fp'])}<br>({COSTE_FP} c/u)"],
             [f"FN<br>{miles(m['fn'])}<br>({COSTE_FN} c/u)", f"VP<br>{miles(m['tp'])}"]]
    fig = go.Figure(go.Heatmap(
        z=z, x=["Sin fallo APS", "Fallo APS"], y=["Sin fallo APS", "Fallo APS"],
        text=texto, texttemplate="%{text}", colorscale="Oranges", showscale=False))
    fig.update_layout(xaxis_title="Predicción", yaxis_title="Real",
                      yaxis_autorange="reversed", height=400, margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Coste de los FP: {miles(COSTE_FP * m['fp'])} · coste de los FN: {miles(COSTE_FN * m['fn'])}")

st.info(
    f"**Decisión:** revisar el APS de todo camión con probabilidad ≥ {f'{u_elegido:.3f}'.replace('.', ',')}. "
    f"Es el umbral de mínimo coste en validación cruzada y es el que usa la API de predicción. "
    f"En el conjunto de prueba dio un coste de {miles(meta['metricas_test']['coste'])}, frente a "
    f"{miles(COSTE_SIN_MODELO)} sin modelo y {miles(COSTE_GANADOR)} del ganador del reto."
)
