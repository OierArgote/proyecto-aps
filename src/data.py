# Este archivo carga los datos y prepara la separación entre variables predictoras y objetivo
# No se establece una ruta fija de Google Drive en el código
# En su lugar, se utiliza una ruta configurable para localizar los archivos de datos
# De esta manera, cada integrante del grupo puede ejecutar el proyecto desde su propio entorno,
# indicando dónde tiene almacenados los archivos CSV.
from pathlib import Path
import pandas as pd

def cargar_datos(ruta_entrenamiento, ruta_test):
    """
    Carga los conjuntos de entrenamiento y test del proyecto APS.

    Parámetros:
        ruta_entrenamiento: ruta del archivo CSV de entrenamiento.
        ruta_test: ruta del archivo CSV de test.

    Devuelve:
        df_entrenamiento: datos de entrenamiento limpios.
        df_test: datos de test limpios.
    """

    # Comprobar que los archivos existen
    ruta_entrenamiento = Path(ruta_entrenamiento)
    ruta_test = Path(ruta_test)

    if not ruta_entrenamiento.exists():
        raise FileNotFoundError(
            f"No se encuentra el archivo: {ruta_entrenamiento}"
        )

    if not ruta_test.exists():
        raise FileNotFoundError(
            f"No se encuentra el archivo: {ruta_test}"
        )

    # Cargar los archivos CSV
    df_entrenamiento = pd.read_csv(
        ruta_entrenamiento,
        skiprows=20,
        na_values="na"
    )

    df_test = pd.read_csv(
        ruta_test,
        skiprows=20,
        na_values="na"
    )

    # Eliminar la variable cd_000
    df_entrenamiento = df_entrenamiento.drop(
        columns=["cd_000"],
        errors="ignore"
    )

    df_test = df_test.drop(
        columns=["cd_000"],
        errors="ignore"
    )

    # Eliminar registros duplicados del entrenamiento
    df_entrenamiento = df_entrenamiento.drop_duplicates().copy()

    # Convertir la variable objetivo a valores numéricos
    equivalencia_clases = {
        "neg": 0,
        "pos": 1
    }

    df_entrenamiento["class"] = (
        df_entrenamiento["class"].map(equivalencia_clases)
    )

    df_test["class"] = (
        df_test["class"].map(equivalencia_clases)
    )

    # Comprobar que la conversión de clases se ha realizado correctamente
    if df_entrenamiento["class"].isna().any():
        raise ValueError("Hay valores de clase no reconocidos en entrenamiento.")

    if df_test["class"].isna().any():
        raise ValueError("Hay valores de clase no reconocidos en test.")

    return df_entrenamiento, df_test