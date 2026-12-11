# Página "Entrenar y comparar" (Persona B)
#
# Panel de entrenamiento en la línea del Lab 6, ampliado con hiperparámetros,
# tratamiento del desbalance, opciones de preparación y matriz de confusión.
# Incluye el botón "Entrenar y publicar" del ejercicio final del Lab 7.

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Añadimos la carpeta principal del proyecto a la ruta
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data import cargar_datos
from src.models import (
    CATALOGO,
    COSTE_FN,
    COSTE_FP,
    PESO_COSTE,
    RANDOM_STATE,
    crear_pipeline_modelo,
    entrenar_y_evaluar,
    muestra_estratificada,
    publicar_en_bentoml,
    separar_X_y,
    variables_finales,
)
from sklearn.model_selection import train_test_split

# Paleta común de la app
AZUL = "#3984C6"     # sin fallo del APS
NARANJA = "#E69A43"  # fallo del APS
GRIS = "#9E9E9E"

st.title("Entrenar y comparar modelos")
st.write(
    """
    Elige un modelo, sus hiperparámetros, cómo tratar el desbalance y cómo
    preparar las variables. Al entrenar verás al momento el coste, las métricas,
    la matriz de confusión y las curvas ROC y precisión-sensibilidad. Cada
    entrenamiento se guarda para compararlo con los anteriores.
    """
)

# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.environ.get(
    "APS_DATA_DIR",
    Path.home() / "Downloads" / "aps+failure+at+scania+trucks",
))
PATH_TRAIN = DATA_DIR / "aps_failure_training_set.csv"
PATH_TEST = DATA_DIR / "aps_failure_test_set.csv"


@st.cache_data
def cargar_datasets():
    return cargar_datos(PATH_TRAIN, PATH_TEST)


df_train, _ = cargar_datasets()   # el conjunto de prueba no se usa aquí
X_completo, y_completo = separar_X_y(df_train)

if "historial" not in st.session_state:
    st.session_state.historial = []
if "ultimo" not in st.session_state:
    st.session_state.ultimo = None

# ---------------------------------------------------------------------------
# Barra lateral: configuración del experimento
# ---------------------------------------------------------------------------
st.sidebar.header("1. Modelo")
nombre_modelo = st.sidebar.selectbox("Algoritmo", list(CATALOGO), index=3)

params = {}
if nombre_modelo == "Regresión logística":
    params["C"] = st.sidebar.select_slider(
        "C (inversa de la regularización)",
        options=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
elif nombre_modelo == "Random Forest":
    params["n_estimators"] = st.sidebar.slider("Número de árboles", 50, 500, 200, 50)
    profundidad = st.sidebar.slider("Profundidad máxima (0 = sin límite)", 0, 40, 0)
    params["max_depth"] = None if profundidad == 0 else profundidad
    params["min_samples_leaf"] = st.sidebar.slider("Mínimo de muestras por hoja", 1, 20, 1)
elif nombre_modelo == "Gradient Boosting (HistGB)":
    params["max_iter"] = st.sidebar.slider("Iteraciones", 50, 800, 300, 50)
    params["learning_rate"] = st.sidebar.select_slider(
        "Tasa de aprendizaje", options=[0.01, 0.03, 0.05, 0.1, 0.2, 0.3], value=0.1)
    params["max_leaf_nodes"] = st.sidebar.slider("Hojas por árbol", 7, 127, 31)
elif nombre_modelo == "LightGBM":
    params["n_estimators"] = st.sidebar.slider("Número de árboles", 50, 1000, 400, 50)
    params["learning_rate"] = st.sidebar.select_slider(
        "Tasa de aprendizaje", options=[0.01, 0.03, 0.05, 0.08, 0.1, 0.2], value=0.05)
    params["num_leaves"] = st.sidebar.slider("Hojas por árbol", 7, 127, 31)
    params["min_child_samples"] = st.sidebar.slider("Mínimo de muestras por hoja", 5, 100, 20)
elif nombre_modelo == "MLP":
    capas = st.sidebar.selectbox("Capas ocultas", ["(32,)", "(64,)", "(64, 32)", "(128, 64)"], index=2)
    params["hidden_layer_sizes"] = tuple(int(c) for c in capas.strip("()").split(",") if c.strip())
    params["alpha"] = st.sidebar.select_slider(
        "Regularización L2 (alpha)", options=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1], value=1e-3)
else:
    st.sidebar.caption("Votación suave de regresión logística, Random Forest y LightGBM.")

st.sidebar.header("2. Desbalance")
opciones_desbalance = {
    "Pesos por coste": "pesos",
    "SMOTE": "smote",
    "Ninguno": "ninguno",
}
if not CATALOGO[nombre_modelo]["pesos"]:
    opciones_desbalance.pop("Pesos por coste")
    st.sidebar.caption("El MLP no admite pesos por clase: se usa SMOTE o nada.")
etiqueta_desbalance = st.sidebar.radio("Técnica", list(opciones_desbalance))
desbalance = opciones_desbalance[etiqueta_desbalance]

peso, smote_ratio = PESO_COSTE, 0.1
if desbalance == "pesos":
    peso = st.sidebar.slider(
        "Peso de la clase 'fallo del APS'", 1, 200, int(PESO_COSTE),
        help=f"Por defecto {COSTE_FN}/{COSTE_FP} = {PESO_COSTE:.0f}: un fallo no detectado cuesta 50 revisiones.")
elif desbalance == "smote":
    smote_ratio = st.sidebar.slider(
        "Proporción de fallos tras SMOTE", 0.05, 1.0, 0.1, 0.05,
        help="Fallos sintéticos hasta que la clase positiva sea esta fracción de la negativa.")

st.sidebar.header("3. Preparación de variables")
usar_h3 = st.sidebar.checkbox("Indicadores de ausencia (H3)", value=True)
repr_hist = st.sidebar.radio("Histogramas (H5)", ["original", "agregada"], horizontal=True)
usar_pca = st.sidebar.checkbox("Reducir con PCA", value=False)
varianza_pca = 0.90
if usar_pca:
    varianza_pca = st.sidebar.slider("Varianza explicada", 0.70, 0.99, 0.90, 0.01)
usar_seleccion = st.sidebar.checkbox("Seleccionar las k variables más importantes (H2)", value=False)
seleccion_k = None
if usar_seleccion:
    seleccion_k = st.sidebar.slider("k", 5, 100, 50, 5)

st.sidebar.header("4. Datos")
fraccion = st.sidebar.slider(
    "Muestra estratificada del entrenamiento (%)", 10, 100, 50, 10,
    help="Porcentaje de los 59.999 camiones que se usa. Conserva la proporción de fallos.") / 100
tam_val = st.sidebar.slider("Tamaño de validación (%)", 10, 40, 20, 5) / 100

entrenar = st.sidebar.button("Entrenar", type="primary", width="stretch")

with st.expander("¿Por qué una muestra y una partición de validación?"):
    st.write(
        f"""
        - El conjunto de **prueba** (16.000 camiones) está reservado para la evaluación
          final y no se usa en esta página. Aquí el entrenamiento se divide en
          entrenamiento y **validación**, de forma estratificada y con semilla {RANDOM_STATE}.
        - Para que la página responda rápido puedes entrenar con una **muestra
          estratificada**: con el 50 % de los datos hay unos 500 fallos, suficientes
          para comparar configuraciones. Las cifras de coste se escalan al tamaño de la
          validación, así que solo son comparables entre entrenamientos con la misma
          muestra y el mismo tamaño de validación.
        - El **umbral óptimo** que se muestra se calcula sobre la validación y es
          orientativo; el umbral definitivo se fija en la página *Coste y umbral*.
        """
    )

# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------
opciones_prep = {
    "usar_h3": usar_h3,
    "representacion_histogramas": repr_hist,
    "usar_pca": usar_pca,
    "varianza_pca": varianza_pca,
}

if entrenar:
    X, y = muestra_estratificada(X_completo, y_completo, fraccion)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=tam_val, stratify=y, random_state=RANDOM_STATE)

    pipeline = crear_pipeline_modelo(
        nombre_modelo, params, desbalance=desbalance, peso=peso,
        opciones_prep=opciones_prep, seleccion_k=seleccion_k, smote_ratio=smote_ratio)

    with st.spinner(f"Entrenando {nombre_modelo} con {len(X_tr):,} camiones..."):
        try:
            res = entrenar_y_evaluar(pipeline, X_tr, y_tr, X_val, y_val)
        except Exception as e:
            st.error(f"No se pudo entrenar el modelo: {e}")
            st.stop()

    res["y_val"] = y_val.to_numpy()
    res["config"] = {
        "modelo": nombre_modelo,
        "params": params,
        "desbalance": desbalance,
        "peso": peso if desbalance == "pesos" else None,
        "smote_ratio": smote_ratio if desbalance == "smote" else None,
        "prep": opciones_prep,
        "seleccion_k": seleccion_k,
        "fraccion": fraccion,
        "tam_val": tam_val,
    }
    res["n_variables"] = len(variables_finales(res["modelo"]) or [])
    st.session_state.ultimo = res

    mo, m05 = res["metricas_opt"], res["metricas_05"]
    st.session_state.historial.append({
        "#": len(st.session_state.historial) + 1,
        "modelo": nombre_modelo,
        "desbalance": etiqueta_desbalance,
        "preparación": (f"{repr_hist}{' + H3' if usar_h3 else ''}"
                        f"{f' + PCA {varianza_pca:.0%}' if usar_pca else ''}"
                        f"{f' + top {seleccion_k}' if seleccion_k else ''}"),
        "muestra": f"{fraccion:.0%}",
        "nº variables": res["n_variables"],
        "coste (u=0,5)": m05["coste"],
        "coste mínimo": mo["coste"],
        "umbral óptimo": round(mo["umbral"], 3),
        "sensibilidad": round(mo["sensibilidad"], 3),
        "precisión": round(mo["precision"], 3),
        "F1": round(mo["f1"], 3),
        "PR-AUC": round(mo["pr_auc"], 3),
        "ROC-AUC": round(mo["roc_auc"], 4),
        "entrenamiento (s)": round(res["tiempo_entrenamiento_s"], 2),
        "hiperparámetros": str(params),
    })

# ---------------------------------------------------------------------------
# Resultados del último entrenamiento
# ---------------------------------------------------------------------------
res = st.session_state.ultimo

if res is None:
    st.info("Configura el experimento en la barra lateral y pulsa **Entrenar**.")
else:
    cfg = res["config"]
    y_val = res["y_val"]
    n_fallos = int(y_val.sum())
    coste_nada = COSTE_FN * n_fallos

    st.header(f"Resultado: {cfg['modelo']}")

    ver = st.radio(
        "Umbral de decisión para las métricas",
        ["Umbral de mínimo coste", "Umbral 0,5 (por defecto)"],
        horizontal=True,
    )
    m = res["metricas_opt"] if ver.startswith("Umbral de mínimo") else res["metricas_05"]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Coste", f"{m['coste']:,}".replace(",", "."),
              delta=f"{m['coste'] - coste_nada:,} frente a no hacer nada".replace(",", "."),
              delta_color="inverse")
    c2.metric("Sensibilidad", f"{m['sensibilidad']:.1%}", help="Fallos del APS detectados")
    c3.metric("Precisión", f"{m['precision']:.1%}", help="Revisiones que eran fallo de verdad")
    c4.metric("F1", f"{m['f1']:.3f}")
    c5.metric("PR-AUC", f"{m['pr_auc']:.3f}", help="Calidad del ranking, sin depender del umbral")
    c6.metric("Entrenamiento", f"{res['tiempo_entrenamiento_s']:.1f} s")

    st.caption(
        f"Validación: {len(y_val):,} camiones, {n_fallos} con fallo del APS. "
        f"No revisar ninguno costaría {coste_nada:,}. Umbral usado: {m['umbral']:.3f}. "
        f"Variables que llegan al modelo: {res['n_variables']}."
        .replace(",", ".")
    )

    col_cm, col_roc, col_pr = st.columns(3)

    with col_cm:
        st.subheader("Matriz de confusión")
        z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
        texto = [[f"VN<br>{m['tn']:,}", f"FP<br>{m['fp']:,}<br>({COSTE_FP} c/u)"],
                 [f"FN<br>{m['fn']:,}<br>({COSTE_FN} c/u)", f"VP<br>{m['tp']:,}"]]
        fig = go.Figure(go.Heatmap(
            z=z, x=["Sin fallo APS", "Fallo APS"], y=["Sin fallo APS", "Fallo APS"],
            text=texto, texttemplate="%{text}", colorscale="Oranges", showscale=False))
        fig.update_layout(xaxis_title="Predicción", yaxis_title="Real",
                          yaxis_autorange="reversed", height=360, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"Se detectan {m['tp']} de {n_fallos} fallos a cambio de revisar "
            f"{m['fp']} camiones sanos. Cada fallo no detectado (FN) cuesta lo mismo "
            f"que 50 revisiones innecesarias (FP)."
        )

    with col_roc:
        st.subheader("Curva ROC")
        cur = res["curvas"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cur["fpr"], y=cur["tpr"], mode="lines",
                                 line=dict(color=NARANJA, width=2),
                                 name=f"AUC = {m['roc_auc']:.3f}"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                 line=dict(color=GRIS, dash="dash"), name="Azar"))
        fig.update_layout(xaxis_title="Tasa de falsos positivos", yaxis_title="Sensibilidad",
                          height=360, margin=dict(t=10), legend=dict(x=0.45, y=0.1))
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Con tan pocos fallos la ROC parece casi perfecta en todos los modelos: "
            "una tasa de FP del 1 % ya son cientos de revisiones. Por eso miramos "
            "también la curva precisión-sensibilidad."
        )

    with col_pr:
        st.subheader("Curva precisión-sensibilidad")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cur["recall"], y=cur["precision"], mode="lines",
                                 line=dict(color=NARANJA, width=2),
                                 name=f"AP = {m['pr_auc']:.3f}"))
        fig.add_hline(y=y_val.mean(), line_dash="dash", line_color=GRIS,
                      annotation_text="Azar", annotation_position="bottom right")
        fig.add_trace(go.Scatter(x=[m["sensibilidad"]], y=[m["precision"]], mode="markers",
                                 marker=dict(size=12, color=AZUL), name="Umbral elegido"))
        fig.update_layout(xaxis_title="Sensibilidad", yaxis_title="Precisión",
                          height=360, margin=dict(t=10), legend=dict(x=0.02, y=0.1))
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "El punto azul es el umbral elegido: para no dejar pasar fallos "
            "aceptamos una precisión baja, porque revisar es barato."
        )

    # -----------------------------------------------------------------------
    # Entrenar y publicar (Lab 7)
    # -----------------------------------------------------------------------
    st.header("Entrenar y publicar en la API")
    st.write(
        """
        Guarda el modelo en el **Model Store de BentoML**, con las variables de
        entrada, la configuración y las métricas en los metadatos, y llama a
        `/recargar` para que la API lo sirva sin reiniciarla.
        """
    )
    cp1, cp2 = st.columns([2, 1])
    url_api = cp1.text_input("Dirección de la API", "http://localhost:3000")
    reentrenar = cp2.checkbox(
        "Reentrenar con todo el entrenamiento", value=True,
        help="Recomendado: el modelo publicado aprende de los 59.999 camiones, "
             "no solo de la muestra.")

    if st.button("Entrenar y publicar", type="primary"):
        modelo = res["modelo"]
        if reentrenar:
            with st.spinner("Reentrenando con todo el conjunto de entrenamiento..."):
                modelo = crear_pipeline_modelo(
                    cfg["modelo"], cfg["params"], desbalance=cfg["desbalance"],
                    peso=cfg["peso"] or PESO_COSTE, opciones_prep=cfg["prep"],
                    seleccion_k=cfg["seleccion_k"], smote_ratio=cfg["smote_ratio"] or 0.1)
                modelo.fit(X_completo, y_completo)

        mo = res["metricas_opt"]
        metadatos = {
            "modelo": cfg["modelo"],
            "hiperparametros": {k: (list(v) if isinstance(v, tuple) else v)
                                for k, v in cfg["params"].items()},
            "desbalance": cfg["desbalance"],
            "preparacion": cfg["prep"],
            "seleccion_k": cfg["seleccion_k"],
            "variables_modelo": variables_finales(modelo),
            "umbral": round(mo["umbral"], 4),
            "metricas_validacion": {
                "coste": mo["coste"],
                "sensibilidad": round(mo["sensibilidad"], 4),
                "precision": round(mo["precision"], 4),
                "f1": round(mo["f1"], 4),
                "pr_auc": round(mo["pr_auc"], 4),
            },
            "entrenado_con_todo": reentrenar,
        }
        try:
            etiqueta, mensaje = publicar_en_bentoml(
                modelo, list(X_completo.columns), metadatos, url_api=url_api)
            st.success(f"Modelo guardado en el Model Store como `{etiqueta}`.")
            if mensaje.startswith("API recargada"):
                st.success(mensaje)
            else:
                st.warning(mensaje + " Arranca la API con `bentoml serve` y vuelve a publicar, "
                           "o reiníciala para que cargue la última versión.")
        except Exception as e:
            st.error(f"No se pudo publicar el modelo: {e}")

# ---------------------------------------------------------------------------
# Comparativa de entrenamientos
# ---------------------------------------------------------------------------
if st.session_state.historial:
    st.header("Comparativa de entrenamientos de la sesión")
    hist = pd.DataFrame(st.session_state.historial)
    st.dataframe(hist, hide_index=True, width="stretch")

    g1, g2 = st.columns(2)
    with g1:
        hist["experimento"] = hist["#"].astype(str) + ". " + hist["modelo"]
        largo = hist.melt(id_vars="experimento", value_vars=["coste (u=0,5)", "coste mínimo"],
                          var_name="umbral", value_name="coste")
        fig = px.bar(largo, x="coste", y="experimento", color="umbral", barmode="group",
                     orientation="h", color_discrete_map={"coste (u=0,5)": GRIS,
                                                          "coste mínimo": NARANJA})
        fig.update_layout(height=120 + 45 * len(hist), yaxis_title="", legend_title="",
                          yaxis=dict(autorange="reversed"), margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Ajustar el umbral reduce el coste en todos los modelos; compara sobre todo la barra naranja.")
    with g2:
        fig = px.scatter(hist, x="entrenamiento (s)", y="coste mínimo", color="modelo",
                         size="nº variables", hover_data=["#", "desbalance", "preparación", "PR-AUC"],
                         text="#")
        fig.update_traces(textposition="top center")
        fig.update_layout(height=120 + 45 * max(len(hist), 4), margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Abajo a la izquierda están los mejores: coste bajo y entrenamiento rápido. "
                   "El tamaño del punto indica cuántas variables usa el modelo.")

    if st.button("Borrar la comparativa"):
        st.session_state.historial = []
        st.session_state.ultimo = None
        st.rerun()
