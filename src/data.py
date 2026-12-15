# Este archivo centraliza la carga de los datos del proyecto APS.

from pathlib import Path
import os

import pandas as pd


# Directorio raíz del proyecto
DIRECTORIO_PROYECTO = Path(__file__).resolve().parent.parent

# Directorio de datos configurable mediante APS_DATA_DIR.
# Si no se indica, se utiliza la carpeta data del proyecto.
DIRECTORIO_DATOS = Path(
    os.environ.get(
        "APS_DATA_DIR",
        DIRECTORIO_PROYECTO / "data"
    )
)

def cargar_datos(
    ruta_entrenamiento=None,
    ruta_test=None
):
    """
    Carga los conjuntos de entrenamiento y test del proyecto APS.

    Si no se indican rutas, utiliza los archivos de la carpeta de datos.

    Devuelve:
        df_entrenamiento: datos de entrenamiento limpios.
        df_test: datos de test limpios.
    """

    # Utilizar las rutas predeterminadas si no se indican otras
    if ruta_entrenamiento is None:
        ruta_entrenamiento = (
            DIRECTORIO_DATOS / "aps_failure_training_set.csv"
        )

    if ruta_test is None:
        ruta_test = (
            DIRECTORIO_DATOS / "aps_failure_test_set.csv"
        )

    ruta_entrenamiento = Path(ruta_entrenamiento)
    ruta_test = Path(ruta_test)

    # Comprobar que los archivos existen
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
        raise ValueError(
            "Hay valores de clase no reconocidos en entrenamiento."
        )

    if df_test["class"].isna().any():
        raise ValueError(
            "Hay valores de clase no reconocidos en test."
        )

    return df_entrenamiento, df_test