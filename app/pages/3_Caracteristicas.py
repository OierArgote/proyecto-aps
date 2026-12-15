from pathlib import Path
import sys

from sklearn.decomposition import PCA
import numpy as np
import plotly.graph_objects as go
import streamlit as st

# Acceso a los módulos del proyecto
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data import cargar_datos
from src.features import crear_pipeline_caracteristicas

# Configuración de la página
st.set_page_config(
    page_title="Características",
    layout="wide"
)

st.title("Preparación y análisis de características")

st.write(
    """
    En esta sección se pueden configurar las opciones de preparación
    de los datos y visualizar el efecto de las transformaciones
    y de la reducción de dimensionalidad.
    """
)

## Carga de datos
#DATA_DIR = (
#    Path.home()
#    / "Downloads"
#    / "aps+failure+at+scania+trucks"
#)
#
#PATH_TRAIN = DATA_DIR / "aps_failure_training_set.csv"
#PATH_TEST = DATA_DIR / "aps_failure_test_set.csv"
#
#
#@st.cache_data
#def cargar_datasets():
#    return cargar_datos(PATH_TRAIN, PATH_TEST)
#
#
#df_train, df_test = cargar_datasets()
#################################################################
# Carga de datos
@st.cache_data
def cargar_datasets():
    return cargar_datos()


df_train, df_test = cargar_datasets()
#################################################################

# Separación de variables predictoras y objetivo
X_train = df_train.drop(columns=["class"])
y_train = df_train["class"]

X_test = df_test.drop(columns=["class"])
y_test = df_test["class"]


# A. Configurar la preparación de los datos
st.header("A. Configurar la preparación de los datos")

st.caption("**Selecciona las opciones para preparar las características.**")

usar_h3 = st.radio(
    "Indicadores de ausencia H3",
    options=[True, False],
    format_func=lambda x: "Sí" if x else "No",
    horizontal=True
)

representacion_histogramas = st.radio(
    "Representación de histogramas H5",
    options=["original", "agregada"],
    format_func=lambda x: "Original" if x == "original" else "Agregada",
    horizontal=True
)

usar_pca = st.radio(
    "Reducción de dimensionalidad mediante PCA",
    options=[True, False],
    format_func=lambda x: "Sí" if x else "No",
    horizontal=True
)

# Aplicar la configuración seleccionada
if st.button("Aplicar configuración", type="primary"):

    pipeline = crear_pipeline_caracteristicas(
        usar_h3=usar_h3,
        representacion_histogramas=representacion_histogramas,
        usar_pca=usar_pca
    )

    X_train_preparado = pipeline.fit_transform(X_train)
    X_test_preparado = pipeline.transform(X_test)

    # Guardar los datos anteriores a la imputación
    X_preparado_inicial = pipeline.named_steps["preparacion"].transform(X_train)

    st.session_state["X_preparado_inicial"] = X_preparado_inicial
    st.session_state["configuracion_aplicada"] = (
        usar_h3,
        representacion_histogramas,
        usar_pca
    )

    st.session_state["pipeline"] = pipeline
    st.session_state["X_train_preparado"] = X_train_preparado
    st.session_state["X_test_preparado"] = X_test_preparado

    st.success("Preparación de características completada.")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Variables de entrenamiento",
            X_train_preparado.shape[1]
        )

    with col2:
        st.metric(
            "Variables de test",
            X_test_preparado.shape[1]
        )

    st.caption("**Dimensiones de los datos preparados:**")

    st.write(
        f"Entrenamiento: {X_train_preparado.shape}"
    )

    st.write(
        f"Test: {X_test_preparado.shape}"
    )

# B. Visualizar el efecto de las transformaciones

configuracion_actual = (
    usar_h3,
    representacion_histogramas,
    usar_pca
)

if st.session_state.get("configuracion_aplicada") == configuracion_actual:

    st.header("B. Efecto de las transformaciones")

    X_inicial = st.session_state["X_preparado_inicial"]
    pipeline = st.session_state["pipeline"]

    transformador = pipeline.named_steps["transformacion"]

    # Seleccionar una variable que tenga valores ausentes
    variables_con_ausentes = [
        col for col in transformador.columnas_numericas_
        if X_inicial[col].isna().any()
    ]

    if variables_con_ausentes:

        variable = st.selectbox(
            "Selecciona una variable para visualizar las transformaciones:",
            options=variables_con_ausentes
        )

        # Valores antes y después de la imputación
        valores_originales = X_inicial[variable]
        mediana = transformador.medianas_[variable]
        valores_imputados = valores_originales.fillna(mediana)

        # Aplicar transformación logarítmica
        valores_log = np.log1p(valores_imputados)

        # Obtener los valores estandarizados
        indice = transformador.columnas_numericas_.index(variable)

        media = transformador.escalador_.mean_[indice]
        escala = transformador.escalador_.scale_[indice]

        valores_estandarizados = (valores_log - media) / escala

        # 1. Imputación por mediana
        st.subheader("1. Imputación por mediana")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.caption("**Antes de imputar**")
        
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=valores_originales.dropna(),
                nbinsx=50,
                name="Valores originales"
            ))
        
            fig.update_layout(
                xaxis_title="Valor de la variable",
                yaxis_title="Frecuencia"
            )
        
            st.plotly_chart(fig, width="stretch", key="imputacion_antes")
        
        with col2:
            st.caption("**Después de imputar**")
        
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=valores_imputados,
                nbinsx=50,
                name="Valores imputados"
            ))
        
            fig.update_layout(
                xaxis_title="Valor de la variable",
                yaxis_title="Frecuencia"
            )
        
            st.plotly_chart(fig, width="stretch", key="imputacion_despues")
        
        
        # 2. Transformación logarítmica
        st.subheader("2. Transformación logarítmica")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.caption("**Antes de aplicar log1p**")
        
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=valores_imputados,
                nbinsx=50
            ))
        
            fig.update_layout(
                xaxis_title="Valor original",
                yaxis_title="Frecuencia"
            )
        
            st.plotly_chart(fig, width="stretch", key="log_antes")
        
        with col2:
            st.caption("**Después de aplicar log1p**")
        
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=valores_log,
                nbinsx=50
            ))
        
            fig.update_layout(
                xaxis_title="Valor transformado",
                yaxis_title="Frecuencia"
            )
        
            st.plotly_chart(fig, width="stretch", key="log_despues")
        
        
        # 3. Estandarización
        st.subheader("3. Estandarización")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.caption("**Antes de estandarizar**")
        
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=valores_log,
                nbinsx=50
            ))
        
            fig.update_layout(
                xaxis_title="Valor transformado",
                yaxis_title="Frecuencia"
            )
        
            st.plotly_chart(fig, width="stretch", key="estandarizacion_antes")
        
        with col2:
            st.caption("**Después de estandarizar**")
        
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=valores_estandarizados,
                nbinsx=50
            ))
        
            fig.update_layout(
                xaxis_title="Valor estandarizado",
                yaxis_title="Frecuencia"
            )
        
            st.plotly_chart(fig, width="stretch", key="estandarizacion_despues")

    # 4. Eliminación de variables correlacionadas
    st.subheader("4. Eliminación de variables correlacionadas")

    transformador_corr = pipeline.named_steps["correlacion"]

    columnas_eliminadas = transformador_corr.columnas_eliminar_
    columnas_conservadas = transformador_corr.columnas_conservar_

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Variables antes de eliminar correlaciones",
            X_inicial.shape[1]
        )

    with col2:
        st.metric(
            "Variables después de eliminar correlaciones",
            len(columnas_conservadas)
        )

    st.write(
        f"Variables eliminadas: {len(columnas_eliminadas)}"
    )

    with st.expander("Consultar variables eliminadas"):
        st.write(columnas_eliminadas)

else:
    st.info(
        "Selecciona las opciones de preparación y pulsa "
        "'Aplicar configuración' para visualizar las transformaciones."
    )

# C. ANÁLISIS Y VISUALIZACIÓN DEL PCA
st.header("C. Análisis de componentes principales — PCA")

st.markdown("""
En este apartado vamos a estudiar y comparar las representaciones
original y agregada mediante PCA.

**Importante:**

- Se utiliza la configuración de indicadores de ausencia seleccionada
  en el apartado A.
- Los indicadores de ausencia se mantienen en los datos, pero se
  excluyen del cálculo del PCA.
- Se analizan siempre las dos representaciones: original y agregada,
  independientemente de cuál esté seleccionada en el apartado A.
- Se calcula el número de componentes necesarios para explicar
  el 90 %, 95 % y 99 % de la varianza.
- Este análisis es independiente de la opción PCA seleccionada
  en el apartado A. Su objetivo es comparar ambas representaciones.
""")

st.divider()


# Configuración con la que se calcularán los resultados
configuracion_pca = (
    usar_h3,
    representacion_histogramas
)

# Botón para ejecutar el análisis
if st.button("Calcular análisis PCA", key="calcular_pca"):

    with st.spinner("Calculando el PCA para ambas representaciones..."):

        resultados_pca = {}

        # Analizar las dos representaciones
        for representacion in ["original", "agregada"]:

            # Crear el pipeline sin aplicar todavía el PCA
            pipeline_pca = crear_pipeline_caracteristicas(
                usar_h3=usar_h3,
                representacion_histogramas=representacion,
                usar_pca=False
            )

            # Ajustar las transformaciones exclusivamente con entrenamiento
            X_transformado = pipeline_pca.fit_transform(X_train)

            # Seleccionar las variables continuas.
            # Los indicadores H3 quedan fuera del PCA.
            columnas_pca = [
                col for col in X_transformado.columns
                if not col.endswith("_missing")
            ]

            X_continuo = X_transformado[columnas_pca]

            # Ajustar un PCA completo para estudiar la varianza
            pca_completo = PCA()
            pca_completo.fit(X_continuo)

            # Varianza explicada acumulada
            varianza_acumulada = np.cumsum(
                pca_completo.explained_variance_ratio_
            )

            # Número de componentes necesarios para cada porcentaje
            componentes_90 = np.argmax(varianza_acumulada >= 0.90) + 1
            componentes_95 = np.argmax(varianza_acumulada >= 0.95) + 1
            componentes_99 = np.argmax(varianza_acumulada >= 0.99) + 1

            resultados_pca[representacion] = {
                "varianza": varianza_acumulada,
                "componentes_90": componentes_90,
                "componentes_95": componentes_95,
                "componentes_99": componentes_99,
                "pca": pca_completo,
                "X_continuo": X_continuo
            }

        # Guardar los resultados en la sesión
        st.session_state["resultados_pca"] = resultados_pca
        st.session_state["configuracion_pca"] = configuracion_pca


# Mostrar resultados si ya se han calculado
if (
    "resultados_pca" in st.session_state
    and st.session_state.get("configuracion_pca") == configuracion_pca
):

    resultados = st.session_state["resultados_pca"]

    # C1. VARIANZA EXPLICADA ACUMULADA
    st.subheader("C1. Varianza explicada acumulada")

    st.write(
        """
        Cada componente principal conserva una parte de la información
        original. La varianza acumulada permite conocer cuánta información
        conservamos al incorporar más componentes.
        """
    )

    fig_pca = go.Figure()

    fig_pca.add_trace(
        go.Scatter(
            x=np.arange(
                1, len(resultados["original"]["varianza"]) + 1
            ),
            y=resultados["original"]["varianza"],
            mode="lines",
            name="Representación original"
        )
    )

    fig_pca.add_trace(
        go.Scatter(
            x=np.arange(
                1, len(resultados["agregada"]["varianza"]) + 1
            ),
            y=resultados["agregada"]["varianza"],
            mode="lines",
            name="Representación agregada"
        )
    )

    # Líneas de referencia
    for porcentaje in [0.90, 0.95, 0.99]:

        fig_pca.add_hline(
            y=porcentaje,
            line_dash="dash",
            annotation_text=f"{porcentaje:.0%}"
        )

    fig_pca.update_layout(
        xaxis_title="Número de componentes principales",
        yaxis_title="Varianza explicada acumulada",
        yaxis=dict(range=[0, 1.02]),
        hovermode="x unified",
        legend_title="Representación"
    )

    st.plotly_chart(fig_pca, width="stretch")

    # C2. COMPONENTES NECESARIOS
    st.subheader("C2. Número de componentes necesarios")

    tabla_pca = {
        "Varianza conservada": ["90 %", "95 %", "99 %"],
        "Representación original": [
            resultados["original"]["componentes_90"],
            resultados["original"]["componentes_95"],
            resultados["original"]["componentes_99"]
        ],
        "Representación agregada": [
            resultados["agregada"]["componentes_90"],
            resultados["agregada"]["componentes_95"],
            resultados["agregada"]["componentes_99"]
        ]
    }

    st.dataframe(
        tabla_pca,
        hide_index=True,
        width="stretch"
    )

    st.info(
        f"""
        Para conservar el 90 % de la varianza se necesitan
        {resultados["original"]["componentes_90"]} componentes en la
        representación original y
        {resultados["agregada"]["componentes_90"]} en la agregada.
        """
    )

    # C3. PROYECCIÓN EN DOS DIMENSIONES
    st.subheader("C3. Proyección de los camiones en dos dimensiones")

    st.write(
        """
        Representamos cada camión mediante sus dos primeras componentes
        principales. El color identifica si el camión presenta un fallo
        del sistema APS.
        """
    )

    # Utilizar la representación seleccionada en el bloque A
    resultado_seleccionado = resultados[representacion_histogramas]

    pca_seleccionado = resultado_seleccionado["pca"]
    X_continuo = resultado_seleccionado["X_continuo"]

    # Seleccionar todos los casos positivos y una muestra de negativos
    indices_positivos = y_train[y_train == 1].index

    indices_negativos = y_train[y_train == 0].sample(
        n=min(4000, (y_train == 0).sum()),
        random_state=42
    ).index

    indices_muestra = indices_negativos.union(indices_positivos)

    # Proyectar la muestra en las dos primeras componentes
    proyeccion = pca_seleccionado.transform(
        X_continuo.loc[indices_muestra]
    )[:, :2]

    etiquetas = y_train.loc[indices_muestra]

    fig_2d = go.Figure()

    # Camiones sin fallo en APS
    mascara_negativos = etiquetas == 0

    fig_2d.add_trace(
        go.Scatter(
            x=proyeccion[mascara_negativos.to_numpy(), 0],
            y=proyeccion[mascara_negativos.to_numpy(), 1],
            mode="markers",
            name="Sin fallo en APS",
            marker=dict(size=5, color="royalblue", opacity=0.4)
        )
    )

    # Camiones con fallo en APS
    mascara_positivos = etiquetas == 1

    fig_2d.add_trace(
        go.Scatter(
            x=proyeccion[mascara_positivos.to_numpy(), 0],
            y=proyeccion[mascara_positivos.to_numpy(), 1],
            mode="markers",
            name="Con fallo en APS",
            marker=dict(size=7, color="red", opacity=0.8)
        )
    )

    fig_2d.update_layout(
        xaxis_title="Primera componente principal — PC1",
        yaxis_title="Segunda componente principal — PC2",
        legend_title="Clase",
        hovermode="closest"
    )

    st.plotly_chart(fig_2d, width="stretch")

    st.caption(
        "La proyección muestra todos los casos positivos y una muestra "
        "aleatoria de hasta 4.000 casos negativos."
    )

else:
    st.info(
        "Pulsa «Calcular análisis PCA» para generar los gráficos y la tabla."
    )