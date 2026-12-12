from pathlib import Path
import sys

from scipy.stats import mannwhitneyu
import numpy as np
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# Acceso a los módulos del proyecto
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data import cargar_datos

st.title("Exploración de los datos")

st.write(
    """
    En esta sección se realiza un análisis exploratorio
    de las variables del conjunto de datos APS.
    Se estudian sus distribuciones, los perfiles de los
    histogramas y las relaciones entre variables.
    """
)

# Carga de datos
DATA_DIR = (
    Path.home()
    / "Downloads"
    / "aps+failure+at+scania+trucks"
)

PATH_TRAIN = DATA_DIR / "aps_failure_training_set.csv"
PATH_TEST = DATA_DIR / "aps_failure_test_set.csv"

@st.cache_data
def cargar_datasets():
    return cargar_datos(PATH_TRAIN, PATH_TEST)

df_train, df_test = cargar_datasets()


# 1. Distribución de las variables por clase
st.header("Distribución de las variables por clase")

st.write(
    """
    Selecciona una variable para comparar su distribución
    entre los registros de clase negativa (sin fallo en APS) y positiva (con fallo en APS).
    """
)

variables = [
    col for col in df_train.select_dtypes(include="number").columns
    if col != "class"
]

indice_aa = variables.index("aa_000") if "aa_000" in variables else 0

variable_seleccionada = st.selectbox(
    "Selecciona una variable:",
    variables,
    index=indice_aa
)

# Separamos los registros según la clase
datos_negativos = df_train[
    df_train["class"] == 0
][variable_seleccionada].dropna()

datos_positivos = df_train[
    df_train["class"] == 1
][variable_seleccionada].dropna()

# Creamos el gráfico con frecuencias relativas
fig = go.Figure()

fig.add_trace(go.Histogram(
    x=datos_negativos,
    name="Clase negativa",
    histnorm="probability density",
    opacity=0.55,
    marker_color="#3984C6",
    nbinsx=50
))

fig.add_trace(go.Histogram(
    x=datos_positivos,
    name="Clase positiva",
    histnorm="probability density",
    opacity=0.55,
    marker_color="#E69A43",
    nbinsx=50
))

fig.update_layout(
    barmode="overlay",
    xaxis_title=variable_seleccionada,
    yaxis_title="Densidad de probabilidad",
    legend_title="Clase",
    height=500
)

st.plotly_chart(fig, use_container_width=True)

# 2. Perfiles medios de los histogramas
st.header("Perfiles medios de los histogramas")

st.write(
    """
    Se compara el perfil medio de los siete grupos de histogramas
    entre los registros de clase negativa y positiva.
    """
)

# Grupos de histogramas
grupos_histogramas = ["ag", "ay", "az", "ba", "cn", "cs", "ee"]

grupo_seleccionado = st.selectbox(
    "Selecciona un grupo de histogramas:",
    grupos_histogramas
)

# Nombres de los diez intervalos
columnas_histograma = [
    f"{grupo_seleccionado}_{i:03d}" for i in range(10)
]

# Calculamos las medias por clase
perfil_negativo = df_train[
    df_train["class"] == 0
][columnas_histograma].mean()

perfil_positivo = df_train[
    df_train["class"] == 1
][columnas_histograma].mean()

# Preparamos el gráfico
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=list(range(10)),
    y=perfil_negativo.values,
    mode="lines+markers",
    name="Clase negativa",
    line=dict(color="#3984C6")
))

fig.add_trace(go.Scatter(
    x=list(range(10)),
    y=perfil_positivo.values,
    mode="lines+markers",
    name="Clase positiva",
    line=dict(color="#E69A43")
))

fig.update_layout(
    xaxis_title="Intervalo del histograma",
    yaxis_title="Valor medio",
    legend_title="Clase",
    height=500,
    xaxis=dict(
        tickmode="array",
        tickvals=list(range(10)),
        ticktext=[f"{i:03d}" for i in range(10)]
    )
)

st.plotly_chart(fig, use_container_width=True)

# 3. Mapa de correlaciones
st.header("Mapa de correlaciones")

st.write(
    """
    Se muestra la correlación de Pearson entre las variables
    seleccionadas. Los valores próximos a 1 indican una relación
    positiva fuerte, mientras que los próximos a -1 indican
    una relación negativa fuerte.
    """
)

# Selección de variables
variables_correlacion = st.multiselect(
    "Selecciona las variables que quieres comparar:",
    variables,
    default=["aa_000", "ag_000", "ba_000"]
)

if len(variables_correlacion) >= 2:
    # Calculamos las correlaciones
    matriz_correlacion = df_train[
        variables_correlacion
    ].corr(method="pearson")

    # Creamos el mapa de calor
    fig = go.Figure(data=go.Heatmap(
        z=matriz_correlacion.values,
        x=matriz_correlacion.columns,
        y=matriz_correlacion.index,
        colorscale="RdBu",
        zmin=-1,
        zmax=1,
        text=matriz_correlacion.round(2).values,
        texttemplate="%{text}",
        colorbar=dict(title="Correlación")
    ))

    fig.update_layout(
        height=600,
        xaxis_title="Variables",
        yaxis_title="Variables"
    )

    st.plotly_chart(fig, use_container_width=True)

else:
    st.info("Selecciona al menos dos variables para mostrar el mapa de correlaciones.")

# 4. Correlaciones dentro de los grupos de histogramas
st.header("Correlaciones dentro de los grupos de histogramas")

st.write(
    """
    Se analiza la correlación entre los diez intervalos de cada
    grupo de histogramas para identificar variables que aportan
    información similar. Este análisis ayuda a justificar
    la agregación de los histogramas.
    """
)

# Selección del grupo
grupo_correlacion = st.selectbox(
    "Selecciona un grupo de histogramas:",
    grupos_histogramas,
    key="grupo_correlacion"
)

# Seleccionamos sus diez intervalos
columnas_grupo = [
    f"{grupo_correlacion}_{i:03d}" for i in range(10)
]

# Calculamos las correlaciones de Pearson
matriz_grupo = df_train[columnas_grupo].corr(method="pearson")

# Representamos la matriz
fig = go.Figure(data=go.Heatmap(
    z=matriz_grupo.values,
    x=matriz_grupo.columns,
    y=matriz_grupo.index,
    colorscale="RdBu",
    zmin=-1,
    zmax=1,
    text=matriz_grupo.round(2).values,
    texttemplate="%{text}",
    colorbar=dict(title="Correlación")
))

fig.update_layout(
    title=f"Correlaciones del grupo {grupo_correlacion}",
    height=600,
    xaxis_title="Intervalos",
    yaxis_title="Intervalos"
)

st.plotly_chart(fig, use_container_width=True)

# Identificamos las parejas con correlación absoluta superior a 0.95
correlaciones_superiores = (
    matriz_grupo.abs()
    .where(
        np.triu(
            np.ones(matriz_grupo.shape),
            k=1
        ).astype(bool)
    )
    .stack()
)

correlaciones_superiores = correlaciones_superiores[
    correlaciones_superiores > 0.95
].sort_values(ascending=False)

st.subheader("Parejas con correlación absoluta superior a 0,95")

if not correlaciones_superiores.empty:
    tabla_correlaciones = correlaciones_superiores.reset_index()
    tabla_correlaciones.columns = [
        "Variable 1", "Variable 2", "Correlación absoluta"
    ]
    st.dataframe(tabla_correlaciones, hide_index=True)

else:
    st.write("No se han encontrado parejas que superen el umbral de 0,95.")

# Almacen en caché
@st.cache_data
def calcular_mann_whitney(df, variables):

    resultados = []

    for variable in variables:

        datos_neg = df.loc[
            df["class"] == 0, variable
        ].dropna()

        datos_pos = df.loc[
            df["class"] == 1, variable
        ].dropna()

        if len(datos_neg) > 0 and len(datos_pos) > 0:

            estadistico, p_valor = mannwhitneyu(
                datos_neg,
                datos_pos,
                alternative="two-sided"
            )

            resultados.append({
                "Variable": variable,
                "Estadístico U": estadistico,
                "Valor p": p_valor
            })

    resultados = pd.DataFrame(resultados)

    return resultados.sort_values("Valor p", ascending=True)

# 5. Contraste estadístico de diferencias entre clases

st.header("Contraste estadístico entre clases")

st.write(
    """
    Se aplica la prueba no paramétrica de Mann–Whitney
    para identificar variables cuya distribución presenta
    diferencias entre los registros de clase negativa y positiva.
    """
)

resultados_mann = calcular_mann_whitney(
    df_train,
    tuple(variables)
)

# Ordenamos los resultados por valor p
resultados_mann = pd.DataFrame(resultados_mann)

resultados_mann = resultados_mann.sort_values(
    "Valor p",
    ascending=True
)

# Mostramos las 15 variables con menor valor p
st.subheader("15 variables con menor valor p")

tabla_mann = resultados_mann.head(15).copy()

# Formato científico para evitar que los valores aparezcan como cero
tabla_mann["Valor p"] = tabla_mann["Valor p"].apply(
    lambda x: f"{x:.2e}"
)

st.dataframe(
    tabla_mann,
    hide_index=True,
    use_container_width=True
)

st.info(
    """
    Los valores p pequeños indican diferencias estadísticamente
    significativas entre las distribuciones de ambas clases.
    Sin embargo, la significación estadística no implica
    necesariamente que una variable tenga capacidad predictiva.
    Además, al realizar muchos contrastes, conviene tener en
    cuenta el problema de las comparaciones múltiples.
    """
)