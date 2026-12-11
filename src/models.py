# Catálogo de modelos, entrenamiento y evaluación (Persona B)
#
# Este módulo lo usan el notebook, la página "Entrenar y comparar" de la app
# y el botón "Entrenar y publicar". Así los tres dan los mismos resultados.
#
# Todo modelo se construye como un único Pipeline de imblearn:
#     preparación de A (src/features.py) -> [SMOTE] -> [selección] -> modelo
# De esta forma la preparación se ajusta dentro de cada partición de la
# validación cruzada (sin fugas de información) y el objeto final recibe
# directamente las 169 variables originales del camión.

import time

import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier

from src.features import crear_pipeline_caracteristicas

# Acuerdos comunes del grupo
RANDOM_STATE = 42
N_SPLITS = 5

# Costes del reto: revisar un camión sano (FP) cuesta 10 y no detectar
# un fallo del APS (FN) cuesta 500
COSTE_FP = 10
COSTE_FN = 500

# Peso de la clase positiva "según el coste": un FN pesa 50 veces un FP
PESO_COSTE = COSTE_FN / COSTE_FP

# Nombre del modelo en el Model Store de BentoML (acordado con C)
NOMBRE_MODELO_BENTO = "aps_modelo"


# ---------------------------------------------------------------------------
# Coste y métricas
# ---------------------------------------------------------------------------
# C desarrolla la versión completa en src/cost.py; aquí está lo mínimo que
# necesitan los modelos para compararse con el mismo criterio.

def coste_total(y_true, y_pred):
    """Coste del reto: 10 x FP + 500 x FN."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(COSTE_FP * fp + COSTE_FN * fn)


def umbral_optimo(y_true, proba, umbrales=None):
    """Devuelve (umbral, coste) que minimiza el coste sobre una rejilla."""
    if umbrales is None:
        umbrales = np.linspace(0.001, 0.999, 999)

    y_true = np.asarray(y_true)
    positivos = y_true == 1
    n_pos = positivos.sum()

    # Cálculo vectorizado: para cada umbral contamos FP y FN
    proba = np.asarray(proba)
    orden = np.sort(proba[positivos])
    orden_neg = np.sort(proba[~positivos])

    fn = np.searchsorted(orden, umbrales, side="left")                  # pos con p < u
    fp = len(orden_neg) - np.searchsorted(orden_neg, umbrales, side="left")  # neg con p >= u
    costes = COSTE_FP * fp + COSTE_FN * fn

    i = int(np.argmin(costes))
    return float(umbrales[i]), int(costes[i])


def calcular_metricas(y_true, proba, umbral=0.5):
    """Métricas de clasificación para un umbral dado."""
    y_pred = (np.asarray(proba) >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "umbral": float(umbral),
        "coste": int(COSTE_FP * fp + COSTE_FN * fn),
        "sensibilidad": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def resumen_metricas(y_true, proba):
    """Métricas con el umbral por defecto (0,5) y con el umbral de mínimo coste."""
    m05 = calcular_metricas(y_true, proba, 0.5)
    u, _ = umbral_optimo(y_true, proba)
    mopt = calcular_metricas(y_true, proba, u)
    return m05, mopt


def curvas(y_true, proba):
    """Datos de las curvas ROC y precisión-sensibilidad."""
    fpr, tpr, _ = roc_curve(y_true, proba)
    prec, rec, _ = precision_recall_curve(y_true, proba)
    return {"fpr": fpr, "tpr": tpr, "precision": prec, "recall": rec}


# ---------------------------------------------------------------------------
# Catálogo de modelos
# ---------------------------------------------------------------------------
# Cada entrada indica:
#   - crear: función que construye el estimador a partir de los parámetros
#   - params: valores por defecto (los que usa la app al arrancar)
#   - rejilla: hiperparámetros que se exploran con GridSearchCV
#   - pesos: si el modelo admite class_weight

def _pesos(desbalance, peso):
    return {0: 1, 1: peso} if desbalance == "pesos" else None


def _crear_lr(p, desbalance, peso):
    return LogisticRegression(
        C=p.get("C", 1.0),
        max_iter=3000,
        class_weight=_pesos(desbalance, peso),
    )


def _crear_rf(p, desbalance, peso):
    return RandomForestClassifier(
        n_estimators=p.get("n_estimators", 300),
        max_depth=p.get("max_depth", None),
        min_samples_leaf=p.get("min_samples_leaf", 1),
        max_features=p.get("max_features", "sqrt"),
        class_weight=_pesos(desbalance, peso),
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def _crear_hgb(p, desbalance, peso):
    return HistGradientBoostingClassifier(
        max_iter=p.get("max_iter", 300),
        learning_rate=p.get("learning_rate", 0.1),
        max_leaf_nodes=p.get("max_leaf_nodes", 31),
        l2_regularization=p.get("l2_regularization", 0.0),
        class_weight=_pesos(desbalance, peso),
        random_state=RANDOM_STATE,
    )


def _crear_lgbm(p, desbalance, peso):
    return LGBMClassifier(
        n_estimators=p.get("n_estimators", 400),
        learning_rate=p.get("learning_rate", 0.05),
        num_leaves=p.get("num_leaves", 31),
        min_child_samples=p.get("min_child_samples", 20),
        subsample=p.get("subsample", 0.8),
        subsample_freq=1,
        colsample_bytree=p.get("colsample_bytree", 0.8),
        class_weight=_pesos(desbalance, peso),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )


def _crear_mlp(p, desbalance, peso):
    # MLPClassifier no admite class_weight: con "pesos" se usa SMOTE
    # (ver crear_pipeline_modelo), que es lo que se hizo en el Lab 5
    capas = p.get("hidden_layer_sizes", (64, 32))
    return MLPClassifier(
        hidden_layer_sizes=tuple(capas),
        alpha=p.get("alpha", 1e-3),
        learning_rate_init=p.get("learning_rate_init", 1e-3),
        early_stopping=True,
        max_iter=300,
        random_state=RANDOM_STATE,
    )


def _crear_ensamblaje(p, desbalance, peso):
    # Votación suave de los tres modelos con mejor equilibrio coste/tiempo
    return VotingClassifier(
        estimators=[
            ("lr", _crear_lr({}, desbalance, peso)),
            ("rf", _crear_rf({"n_estimators": 200, "min_samples_leaf": 2}, desbalance, peso)),
            ("lgbm", _crear_lgbm({}, desbalance, peso)),
        ],
        voting="soft",
        n_jobs=1,
    )


CATALOGO = {
    "Regresión logística": {
        "crear": _crear_lr,
        "params": {"C": 1.0},
        "rejilla": {"C": [0.01, 0.1, 1.0, 10.0]},
        "pesos": True,
    },
    "Random Forest": {
        "crear": _crear_rf,
        "params": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1},
        "rejilla": {"min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.3]},
        "pesos": True,
    },
    "Gradient Boosting (HistGB)": {
        "crear": _crear_hgb,
        "params": {"max_iter": 300, "learning_rate": 0.1, "max_leaf_nodes": 31},
        "rejilla": {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31]},
        "pesos": True,
    },
    "LightGBM": {
        "crear": _crear_lgbm,
        "params": {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31},
        "rejilla": {
            "n_estimators": [300, 600],
            "learning_rate": [0.03, 0.08],
            "num_leaves": [15, 31, 63],
        },
        "pesos": True,
    },
    "MLP": {
        "crear": _crear_mlp,
        "params": {"hidden_layer_sizes": (64, 32), "alpha": 1e-3},
        "rejilla": {"alpha": [1e-4, 1e-3, 1e-2], "hidden_layer_sizes": [(64,), (64, 32)]},
        "pesos": False,
    },
    "Ensamblaje (votación)": {
        "crear": _crear_ensamblaje,
        "params": {},
        "rejilla": {},
        "pesos": True,
    },
}


def crear_modelo(nombre, params=None, desbalance="pesos", peso=PESO_COSTE):
    """Construye el estimador del catálogo con los parámetros indicados."""
    if nombre not in CATALOGO:
        raise ValueError(f"Modelo desconocido: {nombre}. Opciones: {list(CATALOGO)}")
    entrada = CATALOGO[nombre]
    p = {**entrada["params"], **(params or {})}
    return entrada["crear"](p, desbalance, peso)


def crear_pipeline_modelo(
    nombre,
    params=None,
    desbalance="pesos",
    peso=PESO_COSTE,
    opciones_prep=None,
    seleccion_k=None,
    smote_ratio=0.1,
):
    """
    Pipeline completo: preparación de A + desbalance + selección + modelo.

    Parámetros:
        nombre: clave de CATALOGO.
        params: hiperparámetros del modelo (se mezclan con los de por defecto).
        desbalance: "ninguno", "pesos" (class_weight según coste) o "smote".
        peso: peso de la clase positiva cuando desbalance == "pesos".
        opciones_prep: argumentos de crear_pipeline_caracteristicas
            (usar_h3, representacion_histogramas, usar_pca, varianza_pca...).
        seleccion_k: si se indica, conserva solo las k variables más
            importantes según un LightGBM auxiliar (selección por importancia).
        smote_ratio: proporción minoritaria/mayoritaria tras SMOTE.
    """
    opciones_prep = opciones_prep or {}

    # Si el modelo no admite pesos, el desbalance se trata con SMOTE
    if desbalance == "pesos" and not CATALOGO[nombre]["pesos"]:
        desbalance = "smote"

    # imblearn no admite un Pipeline anidado: se copian los pasos de A
    # (preparacion, transformacion, correlacion y, si procede, pca)
    pasos = list(crear_pipeline_caracteristicas(**opciones_prep).steps)

    if desbalance == "smote":
        pasos.append(("smote", SMOTE(sampling_strategy=smote_ratio,
                                     random_state=RANDOM_STATE)))

    if seleccion_k:
        selector = SelectFromModel(
            LGBMClassifier(n_estimators=200, learning_rate=0.05,
                           class_weight={0: 1, 1: PESO_COSTE},
                           random_state=RANDOM_STATE, verbose=-1, n_jobs=-1),
            max_features=int(seleccion_k),
            threshold=-np.inf,
        )
        pasos.append(("seleccion", selector))

    pasos.append(("modelo", crear_modelo(nombre, params, desbalance, peso)))
    return ImbPipeline(pasos)


# ---------------------------------------------------------------------------
# Entrenamiento y evaluación
# ---------------------------------------------------------------------------

def separar_X_y(df):
    """Separa las variables predictoras de la clase."""
    return df.drop(columns=["class"]), df["class"].astype(int)


def particiones_cv(n_splits=N_SPLITS):
    """Las mismas 5 particiones estratificadas para todo el grupo."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def muestra_estratificada(X, y, fraccion, random_state=RANDOM_STATE):
    """Submuestra estratificada (conserva la proporción de fallos)."""
    if fraccion >= 1:
        return X, y
    X_m, _, y_m, _ = train_test_split(
        X, y, train_size=fraccion, stratify=y, random_state=random_state
    )
    return X_m, y_m


def evaluar_cv(pipeline, X, y, cv=None):
    """
    Validación cruzada estratificada con predicciones fuera de partición.

    Devuelve un diccionario con las probabilidades OOF, las métricas con
    umbral 0,5 y con el umbral de mínimo coste, y los tiempos medios.
    """
    cv = cv or particiones_cv()
    proba = np.zeros(len(y))
    t_fit, t_pred = [], []

    for idx_tr, idx_va in cv.split(X, y):
        modelo = clone(pipeline)
        t0 = time.perf_counter()
        modelo.fit(X.iloc[idx_tr], y.iloc[idx_tr])
        t1 = time.perf_counter()
        proba[idx_va] = modelo.predict_proba(X.iloc[idx_va])[:, 1]
        t2 = time.perf_counter()
        t_fit.append(t1 - t0)
        t_pred.append((t2 - t1) / len(idx_va) * 1000)  # ms por camión

    m05, mopt = resumen_metricas(y, proba)
    return {
        "proba": proba,
        "metricas_05": m05,
        "metricas_opt": mopt,
        "tiempo_entrenamiento_s": float(np.mean(t_fit)),
        "tiempo_inferencia_ms": float(np.mean(t_pred)),
    }


def entrenar_y_evaluar(pipeline, X_train, y_train, X_val, y_val):
    """
    Entrena en un conjunto y evalúa en otro (lo usa la app).

    El umbral de mínimo coste se busca sobre el conjunto de validación;
    es orientativo, el umbral definitivo lo fija C en validación cruzada.
    """
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    t1 = time.perf_counter()
    proba = pipeline.predict_proba(X_val)[:, 1]
    t2 = time.perf_counter()

    m05, mopt = resumen_metricas(y_val, proba)
    return {
        "modelo": pipeline,
        "proba": proba,
        "metricas_05": m05,
        "metricas_opt": mopt,
        "curvas": curvas(y_val, proba),
        "tiempo_entrenamiento_s": t1 - t0,
        "tiempo_inferencia_ms": (t2 - t1) / len(y_val) * 1000,
    }


def fila_resultados(nombre, res, extra=None):
    """Convierte un resultado de evaluar_cv en una fila de tabla comparativa."""
    m, mo = res["metricas_05"], res["metricas_opt"]
    fila = {
        "modelo": nombre,
        "coste (u=0,5)": m["coste"],
        "coste mínimo": mo["coste"],
        "umbral óptimo": round(mo["umbral"], 3),
        "sensibilidad": round(mo["sensibilidad"], 3),
        "precisión": round(mo["precision"], 3),
        "F1": round(mo["f1"], 3),
        "PR-AUC": round(mo["pr_auc"], 3),
        "ROC-AUC": round(mo["roc_auc"], 4),
        "entrenamiento (s)": round(res["tiempo_entrenamiento_s"], 1),
        "inferencia (ms/camión)": round(res["tiempo_inferencia_ms"], 4),
    }
    if extra:
        fila.update(extra)
    return fila


def variables_finales(pipeline):
    """Nombres de las variables que llegan al modelo tras la preparación."""
    nombres = None
    pasos_prep = [p for n, p in pipeline.steps
                  if n in ("preparacion", "transformacion", "correlacion", "pca")]
    ultimo = pasos_prep[-1]
    if hasattr(ultimo, "columnas_conservar_"):
        nombres = list(ultimo.columnas_conservar_)
    elif hasattr(ultimo, "pca_"):
        n = ultimo.pca_.n_components_
        nombres = [f"PC{i + 1}" for i in range(n)] + list(ultimo.columnas_h3_)
    if nombres is not None and "seleccion" in pipeline.named_steps:
        mascara = pipeline.named_steps["seleccion"].get_support()
        nombres = [n for n, m in zip(nombres, mascara) if m]
    return nombres


# ---------------------------------------------------------------------------
# Guardado y publicación
# ---------------------------------------------------------------------------

def guardar_modelo_local(pipeline, ruta, metadatos=None):
    """Guarda el pipeline con joblib y sus metadatos en un .json al lado."""
    import json
    from pathlib import Path

    import joblib

    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ruta)
    if metadatos is not None:
        ruta.with_suffix(".json").write_text(
            json.dumps(metadatos, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return ruta


def publicar_en_bentoml(pipeline, variables_entrada, metadatos,
                        url_api="http://localhost:3000", nombre=NOMBRE_MODELO_BENTO):
    """
    Guarda el pipeline en el Model Store de BentoML y pide a la API que lo
    recargue (ejercicio final del Lab 7).

    Devuelve (etiqueta_modelo, mensaje_recarga). Si la API no está arrancada,
    el modelo queda guardado igualmente y se avisa en el mensaje.
    """
    import bentoml
    import requests

    def _limpiar(v):
        # BentoML solo admite tipos básicos en los metadatos
        if isinstance(v, dict):
            return {str(k): _limpiar(x) for k, x in v.items() if x is not None}
        if isinstance(v, (list, tuple)):
            return [_limpiar(x) for x in v]
        if isinstance(v, np.generic):
            return v.item()
        return v

    meta = _limpiar({
        "variables": list(variables_entrada),
        "n_variables": len(variables_entrada),
        **metadatos,
    })
    modelo_bento = bentoml.sklearn.save_model(
        nombre,
        pipeline,
        metadata=meta,
        signatures={"predict_proba": {"batchable": True}},
    )

    try:
        r = requests.post(f"{url_api}/recargar", json={}, timeout=30)
        r.raise_for_status()
        mensaje = f"API recargada: {r.text}"
    except requests.RequestException as e:
        mensaje = f"Modelo guardado, pero no se pudo llamar a /recargar ({e.__class__.__name__})."

    return str(modelo_bento.tag), mensaje
