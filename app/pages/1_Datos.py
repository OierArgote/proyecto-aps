from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Añadimos la carpeta principal del proyecto a la ruta
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data import cargar_datos

st.title("Datos")
st.write("Información general del conjunto de datos APS.")

# Rutas de los archivos
DATA_DIR = (
    Path.home()
    / "Downloads"
    / "aps+failure+at+scania+trucks"
)

PATH_TRAIN = DATA_DIR / "aps_failure_training_set.csv"
PATH_TEST = DATA_DIR / "aps_failure_test_set.csv"

# Carga de datos
@st.cache_data
def cargar_datasets():
    return cargar_datos(PATH_TRAIN, PATH_TEST)

df_train, df_test = cargar_datasets()

# Información general
st.header("Información del conjunto de datos")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Registros de entrenamiento", f"{len(df_train):,}")

with col2:
    st.metric("Registros de test", f"{len(df_test):,}")

with col3:
    st.metric("Variables predictoras", df_train.shape[1] - 1)

# Limpieza y preparación de los datos
st.header("Limpieza y preparación de los datos")

st.write(
    """
    Antes del análisis se realizaron las siguientes operaciones:
    """
)

st.markdown(
    """
    - Eliminación de la variable `cd_000`, por no presentar
      variabilidad en sus valores observados.
    - Eliminación de 1 registro duplicado del conjunto de entrenamiento.
    - Conversión de la variable objetivo `class` a formato binario:
      0 para la clase negativa y 1 para la positiva.
    - Identificación de valores ausentes, que se mantienen
      para su posterior tratamiento.
    """
)

# Distribución de clases
st.header("Distribución de clases")

conteo_clases = df_train["class"].value_counts().sort_index()

distribucion = pd.DataFrame({
    "Clase": ["Negativa", "Positiva"],
    "Registros": [
        conteo_clases.get(0, 0),
        conteo_clases.get(1, 0)
    ]
})

fig = go.Figure()

fig.add_trace(go.Bar(
    x=distribucion["Clase"],
    y=distribucion["Registros"],
    marker_color=["#3984C6", "#E69A43"],
    text=distribucion["Registros"],
    textposition="outside"
))

fig.update_layout(
    xaxis_title="Clase",
    yaxis_title="Número de registros",
    showlegend=False,
    height=400
)

st.plotly_chart(fig, use_container_width=True)

st.dataframe(distribucion, hide_index=True)

porcentaje_positivos = (
    conteo_clases.get(1, 0) / len(df_train) * 100
)

st.write(
    f"El porcentaje de casos positivos es "
    f"del {porcentaje_positivos:.2f} %."
)

# Valores ausentes
st.header("Análisis de valores ausentes")

# Calculamos los valores ausentes de cada variable predictora
df_predictoras = df_train.drop(columns=["class"])

resumen_ausentes = pd.DataFrame({
    "Variable": df_predictoras.columns,
    "Valores ausentes": df_predictoras.isna().sum().values,
    "Porcentaje ausente": (
        df_predictoras.isna().mean().values * 100
    )
})

resumen_ausentes = resumen_ausentes.sort_values(
    "Porcentaje ausente",
    ascending=False
)

# Métricas generales
col1, col2 = st.columns(2)

with col1:
    porcentaje_total = df_predictoras.isna().sum().sum() / (
        df_predictoras.shape[0] * df_predictoras.shape[1]
    ) * 100

    st.write(
    "Número total de valores ausentes:",
    df_predictoras.isna().sum().sum()
    )

    st.metric(
        "Porcentaje total de valores ausentes",
        f"{porcentaje_total:.2f} %"
    )

with col2:
    variables_con_ausentes = (
        df_predictoras.isna().any().sum()
    )

    st.metric(
        "Variables con valores ausentes",
        variables_con_ausentes
    )

# Filtro por porcentaje de valores ausentes
umbral = st.slider(
    "Porcentaje mínimo de valores ausentes",
    min_value=0,
    max_value=100,
    value=0,
    step=5
)

datos_filtrados = resumen_ausentes[
    resumen_ausentes["Porcentaje ausente"] >= umbral
]

st.write(
    f"Variables que cumplen el filtro: {len(datos_filtrados)}"
)

st.dataframe(
    datos_filtrados,
    hide_index=True,
    use_container_width=True
)

# Gráfico de las 20 variables con más valores ausentes
st.subheader("Variables con más valores ausentes")

datos_grafico = datos_filtrados.head(20)

if not datos_grafico.empty:
    st.bar_chart(
        datos_grafico.set_index("Variable")[
            "Porcentaje ausente"
        ]
    )
else:
    st.write("No hay variables que cumplan el filtro.")

# Comparación de valores ausentes por clase
st.subheader("Comparación de valores ausentes por clase")

df_neg = df_train[df_train["class"] == 0].drop(columns=["class"])
df_pos = df_train[df_train["class"] == 1].drop(columns=["class"])

ausentes_por_clase = pd.DataFrame({
    "Variable": df_neg.columns,
    "Clase negativa": df_neg.isna().mean().values * 100,
    "Clase positiva": df_pos.isna().mean().values * 100
})

# Seleccionamos las 15 variables con más valores ausentes
variables_top15 = resumen_ausentes.head(15)["Variable"]

datos_grafico = ausentes_por_clase[
    ausentes_por_clase["Variable"].isin(variables_top15)
].copy()

# Ordenamos las variables según el porcentaje global de ausencias
orden_variables = resumen_ausentes[
    resumen_ausentes["Variable"].isin(variables_top15)
]["Variable"].tolist()

datos_grafico["Variable"] = pd.Categorical(
    datos_grafico["Variable"],
    categories=orden_variables,
    ordered=True
)

datos_grafico = datos_grafico.sort_values("Variable")

# Gráfico de barras horizontales agrupadas
fig = go.Figure()

fig.add_trace(go.Bar(
    y=datos_grafico["Variable"],
    x=datos_grafico["Clase negativa"],
    name="Clase negativa",
    orientation="h",
    marker_color="blue"
))

fig.add_trace(go.Bar(
    y=datos_grafico["Variable"],
    x=datos_grafico["Clase positiva"],
    name="Clase positiva",
    orientation="h",
    marker_color="orange"
))

fig.update_layout(
    barmode="group",
    xaxis_title="Porcentaje de valores ausentes (%)",
    yaxis_title="Variable",
    legend_title="Clase",
    height=600
)

st.plotly_chart(fig, use_container_width=True)

# Variables de tipo histograma
st.header("Variables de tipo histograma")

st.write(
    """
    El conjunto de datos contiene 7 grupos de histogramas,
    cada uno formado por 10 intervalos. En total, representan
    70 variables que describen características de las señales
    registradas en los camiones.
    """
)

st.write("Grupos: `ag`, `ay`, `az`, `ba`, `cn`, `cs` y `ee`.")

st.metric("Variables de histograma", 70)