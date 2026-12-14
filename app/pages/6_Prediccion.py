# Página "Predicción" (Persona C)
#
# Envía camiones a la API de BentoML (bentoml/service.py) y muestra la decisión
# de taller. No carga ningún modelo: todo lo que sabe del modelo (versión,
# variables y umbral) se lo pregunta a la API.

import io
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.cost import COSTE_FN, COSTE_FP, coste_total
from src.data import cargar_datos

AZUL = "#3984C6"     # sin fallo del APS
NARANJA = "#E69A43"  # fallo del APS
GRIS = "#9E9E9E"
MAX_FILAS = 5000     # tope de camiones por petición desde un CSV

URL_POR_DEFECTO = os.environ.get("APS_API_URL", "http://localhost:3000")
DATA_DIR = Path(os.environ.get("APS_DATA_DIR", ROOT / "data"))


def coma(x, decimales=4):
    """0.013087 -> '0,0131'."""
    return f"{x:.{decimales}f}".replace(".", ",")


def miles(v):
    """10450 -> '10.450'."""
    return f"{v:,}".replace(",", ".")


def llamar(url, endpoint, cuerpo):
    r = requests.post(f"{url}/{endpoint}", json=cuerpo, timeout=60)
    r.raise_for_status()
    return r.json()


st.title("Predicción con la API")
st.write(
    """
    Elige un camión del conjunto de prueba o sube un CSV. La página se lo envía a
    la API de BentoML, que devuelve la probabilidad de fallo del APS y si
    conviene revisarlo en el taller. El modelo, sus variables y el umbral
    los pone la API, no esta página.
    """
)

# ---------------------------------------------------------------------------
# Estado de la API
# ---------------------------------------------------------------------------
url = st.sidebar.text_input("Dirección de la API", URL_POR_DEFECTO).rstrip("/")

try:
    info = llamar(url, "version", {})
    esperadas = llamar(url, "variables", {})
except requests.ConnectionError:
    st.error(f"La API no responde en {url}. Arráncala en otra terminal y pulsa «Reintentar».")
    st.code("source .venv/bin/activate\npython bentoml/save_model.py   # solo la primera vez\n"
            "cd bentoml\nbentoml serve service:APS", language="bash")
    st.button("Reintentar")
    st.stop()
except requests.RequestException as e:
    st.error(f"La API respondió con un error: {e}")
    st.stop()

umbral = info["umbral"]
c1, c2, c3 = st.columns([2, 1, 1])
c1.metric("Modelo que sirve la API", info["version"])
c2.metric("Umbral de decisión", coma(umbral))
c3.metric("Variables del modelo", len(esperadas))
with st.expander("Variables que espera el modelo"):
    st.dataframe(pd.DataFrame({"variable": esperadas}), hide_index=True, height=250)

# ---------------------------------------------------------------------------
# Camiones a enviar
# ---------------------------------------------------------------------------


@st.cache_data
def cargar_test():
    try:
        return cargar_datos(DATA_DIR / "aps_failure_training_set.csv",
                            DATA_DIR / "aps_failure_test_set.csv")[1]
    except FileNotFoundError:
        return None


def leer_csv(archivo):
    """Lee un CSV con el formato del dataset (con o sin las 20 líneas de cabecera)."""
    lineas = archivo.getvalue().decode("utf-8", errors="replace").splitlines()
    inicio = next((i for i, l in enumerate(lineas)
                   if l.startswith(("class,", '"class"', "aa_000"))), 0)
    df = pd.read_csv(io.StringIO("\n".join(lineas[inicio:])), na_values="na")
    if "class" in df and not pd.api.types.is_numeric_dtype(df["class"]):
        df["class"] = df["class"].map({"neg": 0, "pos": 1})
    return df


test = cargar_test()
origenes = ["Camión del conjunto de prueba", "Subir un CSV"]
origen = st.radio("Origen de los camiones", origenes, horizontal=True,
                  index=0 if test is not None else 1)

if origen == origenes[0]:
    if test is None:
        st.error(f"No se encuentran los CSV en {DATA_DIR}. Descárgalos en esa carpeta "
                 "(o indica otra con APS_DATA_DIR), o sube un CSV.")
        st.stop()
    col_a, col_b = st.columns(2)
    filtro = col_a.radio("Mostrar camiones", ["Con fallo del APS", "Sin fallo del APS"], horizontal=True)
    sub = test[test["class"] == int(filtro.startswith("Con"))]
    n = col_b.number_input(f"Camión (de {len(sub):,})".replace(",", "."), 1, len(sub), 1)
    camiones = sub.iloc[[n - 1]].reset_index(drop=True)
else:
    archivo = st.file_uploader("CSV con camiones", type="csv",
                               help="Mismas columnas que el dataset original (aa_000, ab_000...). "
                                    "Los valores ausentes pueden ser «na» o estar vacíos.")
    if archivo is None:
        st.info("Sube un CSV para predecir. Puedes probar con un trozo de `aps_failure_test_set.csv`.")
        st.stop()
    camiones = leer_csv(archivo)
    if camiones.empty or not set(esperadas) & set(camiones.columns):
        st.error("El CSV no contiene ninguna de las variables del modelo. "
                 "Revisa que tenga la cabecera (aa_000, ab_000...).")
        st.stop()
    if len(camiones) > MAX_FILAS:
        st.warning(f"Solo se envían los {miles(MAX_FILAS)} primeros camiones de {miles(len(camiones))}.")
        camiones = camiones.head(MAX_FILAS)
    sobran = sorted(set(camiones.columns) - set(esperadas) - {"class"})
    faltan = len(set(esperadas) - set(camiones.columns))
    if sobran or faltan:
        st.caption(f"Columnas que el modelo no usa: {len(sobran)}. "
                   f"Variables del modelo que faltan en el CSV: {faltan} (se tratan como ausentes).")

real = camiones["class"] if "class" in camiones else None

# ---------------------------------------------------------------------------
# Llamada a la API
# ---------------------------------------------------------------------------
X = camiones.reindex(columns=esperadas)
cuerpo = {"camiones": [{k: (None if pd.isna(v) else float(v)) for k, v in fila.items()}
                       for fila in X.to_dict("records")]}
try:
    resultado = pd.DataFrame(llamar(url, "predecir", cuerpo))
except requests.ConnectionError:
    st.error(f"La API dejó de responder en {url}.")
    st.stop()
except requests.RequestException as e:
    detalle = e.response.text if e.response is not None else str(e)
    st.error(f"La API rechazó la petición: {detalle}")
    st.stop()

# ---------------------------------------------------------------------------
# Resultado
# ---------------------------------------------------------------------------
st.header("Decisión")

if len(resultado) == 1:
    p, revisar = resultado.loc[0, "probabilidad"], bool(resultado.loc[0, "revisar"])
    if revisar:
        st.warning(f"**Revisar el APS de este camión.** Probabilidad de fallo {coma(p)} ≥ umbral {coma(umbral)}.")
    else:
        st.success(f"**No hace falta revisarlo.** Probabilidad de fallo {coma(p)} < umbral {coma(umbral)}.")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[1e-4, p], y=[0, 0], mode="lines",
                             line=dict(color=NARANJA if revisar else AZUL, width=18)))
    fig.add_vline(x=umbral, line=dict(color=GRIS, dash="dash"),
                  annotation_text=f"Umbral {coma(umbral, 3)}", annotation_position="top")
    fig.update_layout(xaxis_type="log", xaxis_range=[-4, 0], xaxis_tickvals=[1e-4, 1e-3, 1e-2, 1e-1, 1], xaxis_ticktext=["0,0001", "0,001", "0,01", "0,1", "1"], yaxis_visible=False, showlegend=False,
                      xaxis_title="Probabilidad de fallo del APS (escala logarítmica)",
                      height=170, margin=dict(t=40, b=10, l=10, r=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("La barra llega hasta la probabilidad que da el modelo. "
               "Si pasa la línea del umbral, el camión se manda al taller.")

    if real is not None and pd.notna(real.iloc[0]):
        fallo = int(real.iloc[0]) == 1
        if fallo == revisar:
            st.info(f"Realidad: {'fallo del APS' if fallo else 'sin fallo del APS'}. La decisión es correcta.")
        elif revisar:
            st.info(f"Realidad: sin fallo del APS. Revisión innecesaria (falso positivo): cuesta {COSTE_FP}.")
        else:
            st.info(f"Realidad: fallo del APS. No se detecta (falso negativo): cuesta {COSTE_FN}.")

    # ---- Por qué decide así: valores SHAP que calcula la API (/explicar) ----
    st.header("Por qué esta decisión")
    try:
        exp = llamar(url, "explicar", {"camion": cuerpo["camiones"][0], "n": 10})
    except requests.RequestException:
        exp = None
        st.info("La API no ofrece /explicar. Reiníciala (`bentoml serve service:APS`) para ver la explicación.")
    if exp:
        c = exp["contribuciones"]
        nombres = [f"{k['variable']} = {miles(round(k['valor'])) if k['valor'] is not None else 'ausente'}"
                   for k in c] + ["Otras variables", "Valor base"]
        # Cascada de abajo arriba: valor base, las variables de menos a más peso y el total
        pasos = [("Valor base (camión medio)", exp["base"])] + \
                [(n_, k["contribucion"]) for n_, k in zip(nombres[:len(c)], c)][::-1] + \
                [("Otras variables", exp["resto"])]
        fig = go.Figure(go.Waterfall(
            orientation="h", y=[a for a, _ in pasos] + ["Resultado del modelo"],
            x=[b for _, b in pasos] + [0], measure=["absolute"] + ["relative"] * (len(pasos) - 1) + ["total"],
            increasing=dict(marker_color=NARANJA), decreasing=dict(marker_color=AZUL),
            totals=dict(marker_color=GRIS), connector=dict(line=dict(color=GRIS, width=1))))
        fig.update_layout(height=420, showlegend=False, margin=dict(t=10, b=40, l=10, r=10),
                          xaxis_title="Contribución al riesgo (log-odds). Naranja sube el riesgo, azul lo baja",
                          yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"Parte del camión medio ({coma(exp['base'], 2)}) y cada variable suma o resta. "
            f"El resultado ({coma(exp['total'], 2)}) equivale a una probabilidad de {coma(p)}. "
            "Los valores SHAP los calcula la API sobre las variables ya preparadas por el pipeline.")
else:
    a_revisar = int(resultado["revisar"].sum())
    m1, m2 = st.columns(2)
    m1.metric("Camiones enviados", miles(len(resultado)))
    m2.metric("A revisar en el taller", f"{miles(a_revisar)} ({a_revisar / len(resultado):.1%})".replace(".", ","))

    tabla = pd.DataFrame({"camión": range(1, len(resultado) + 1),
                          "probabilidad": resultado["probabilidad"],
                          "revisar": resultado["revisar"]})
    if real is not None and real.notna().all():
        y = real.astype(int).to_numpy()
        tabla["realidad"] = ["Fallo del APS" if v else "Sin fallo del APS" for v in y]
        fn, tp = int(((y == 1) & ~resultado["revisar"]).sum()), int(((y == 1) & resultado["revisar"]).sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Fallos detectados", f"{tp} de {tp + fn}")
        c2.metric("Coste de estas decisiones", miles(coste_total(y, resultado["revisar"].astype(int))))
        c3.metric("Coste sin revisar ninguno", miles(COSTE_FN * (tp + fn)))

    st.dataframe(tabla.sort_values("probabilidad", ascending=False), hide_index=True, height=360,
                 column_config={"probabilidad": st.column_config.NumberColumn(format="%.4f")})
    st.caption("Ordenados de más a menos probable. «Revisar» es verdadero cuando la probabilidad "
               f"alcanza el umbral {coma(umbral)}.")
