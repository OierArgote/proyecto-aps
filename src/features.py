import numpy as np
import pandas as pd


from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# VARIABLES_H3: las 13 variables que utilizamos para estudiar si los valores ausentes contienen información predictiva.
# Variables utilizadas para crear los indicadores de ausencia H3
VARIABLES_H3 = [
    "br_000", "bq_000", "bp_000", "bo_000",
    "bn_000", "bm_000", "bl_000", "bk_000",
    "ad_000", "cg_000", "ch_000", "cf_000", "co_000"
]

# HISTOGRAMAS_H5: los siete grupos de histogramas que analizamos en el notebook.
# Prefijos de los grupos de histogramas H5
HISTOGRAMAS_H5 = [
    "ag", "ay", "az", "ba", "cn", "cs", "ee"
]

# Se crea transformador H3 y H5
# Opciones de configuración: con/sin indicadores de ausencia H3 y histogramas originales o histogramas H5
class PrepararCaracteristicas(BaseEstimator, TransformerMixin):
    """
    Crea los indicadores de ausencia H3 y transforma los histogramas H5.
    """

    def __init__(
        self,
        usar_h3=True,
        representacion_histogramas="original"
    ):
        self.usar_h3 = usar_h3
        self.representacion_histogramas = representacion_histogramas

    def fit(self, X, y=None):
        # Comprobar que se utiliza una representación válida
        if self.representacion_histogramas not in ["original", "agregada"]:
            raise ValueError(
                "La representación debe ser 'original' o 'agregada'."
            )

        # Guardar las columnas originales
        self.columnas_ = list(X.columns)

        # Comprobar que existen las variables necesarias para H3
        if self.usar_h3:
            faltantes = [
                col for col in VARIABLES_H3
                if col not in X.columns
            ]

            if faltantes:
                raise ValueError(
                    f"Faltan variables necesarias para H3: {faltantes}"
                )

        # Comprobar que existen los histogramas necesarios para H5
        if self.representacion_histogramas == "agregada":
            columnas_histograma = [
                f"{prefijo}_{i:03d}"
                for prefijo in HISTOGRAMAS_H5
                for i in range(10)
            ]

            faltantes = [
                col for col in columnas_histograma
                if col not in X.columns
            ]

            if faltantes:
                raise ValueError(
                    f"Faltan variables de histogramas: {faltantes}"
                )

        return self

    def transform(self, X):
        X = X.copy()

        # Crear los indicadores de ausencia H3
        if self.usar_h3:
            indicadores = X[VARIABLES_H3].isna().astype(int)
            indicadores.columns = [
                col + "_missing" for col in VARIABLES_H3
            ]
            X = pd.concat([X, indicadores], axis=1)

        # Crear los agregados H5
        if self.representacion_histogramas == "agregada":
            for prefijo in HISTOGRAMAS_H5:
                columnas = [
                    f"{prefijo}_{i:03d}" for i in range(10)
                ]

                X[f"{prefijo}_total"] = X[columnas].sum(
                    axis=1, min_count=10
                )

                X[f"{prefijo}_central"] = X[
                    [f"{prefijo}_004", f"{prefijo}_005"]
                ].mean(axis=1)

                X[f"{prefijo}_dispersion"] = X[columnas].std(axis=1)

            # Eliminar los intervalos originales
            columnas_originales = [
                f"{prefijo}_{i:03d}"
                for prefijo in HISTOGRAMAS_H5
                for i in range(10)
            ]

            X = X.drop(columns=columnas_originales)

        # Organizar las columnas
        columnas_h3 = [
            col for col in X.columns
            if col.endswith("_missing")
        ]

        columnas_histograma = [
            col for col in X.columns
            if any(
                col.startswith(prefijo + "_")
                for prefijo in HISTOGRAMAS_H5
            )
        ]

        columnas_individuales = [
            col for col in X.columns
            if col not in columnas_h3
            and col not in columnas_histograma
        ]

        X = X[
            columnas_individuales
            + columnas_histograma
            + columnas_h3
        ]

        return X

# Transformaciones:
    # Imputación valores ausentes mediante la mediana
    # Transformación logarítmica
    # Estandarización
class TransformarVariables(BaseEstimator, TransformerMixin):
    """
    Imputa los valores ausentes, aplica log1p y estandariza
    las variables numéricas.
    """

    def fit(self, X, y=None):
        self.columnas_ = list(X.columns)

        # Identificar los indicadores H3
        self.columnas_h3_ = [
            col for col in X.columns
            if col.endswith("_missing")
        ]

        # Identificar las variables que se transformarán
        self.columnas_numericas_ = [
            col for col in X.select_dtypes(include="number").columns
            if col not in self.columnas_h3_
        ]

        # Calcular las medianas utilizando solo entrenamiento
        self.medianas_ = X[self.columnas_].median()

        X_imputado = X.fillna(self.medianas_)

        # Ajustar el escalador después de aplicar log1p
        X_transformado = X_imputado.copy()

        X_transformado[self.columnas_numericas_] = np.log1p(
            X_transformado[self.columnas_numericas_]
        )

        self.escalador_ = StandardScaler()

        self.escalador_.fit(
            X_transformado[self.columnas_numericas_]
        )

        return self

    def transform(self, X):
        X = X[self.columnas_].copy()

        # Imputar con las medianas calculadas en entrenamiento
        X = X.fillna(self.medianas_)

        # Aplicar log1p a las variables numéricas
        X[self.columnas_numericas_] = np.log1p(
            X[self.columnas_numericas_]
        )

        # Estandarizar utilizando el escalador de entrenamiento
        X[self.columnas_numericas_] = self.escalador_.transform(
            X[self.columnas_numericas_]
        )

        return X

# Eliminación de variables correlacionadas superior a 0,95
class EliminarCorrelacion(BaseEstimator, TransformerMixin):
    """
    Elimina variables con correlación absoluta superior al umbral.
    """

    def __init__(self, umbral=0.95):
        self.umbral = umbral

    def fit(self, X, y=None):
        # Excluir los indicadores H3 del análisis de correlación
        self.columnas_h3_ = [
            col for col in X.columns
            if col.endswith("_missing")
        ]

        self.columnas_numericas_ = [
            col for col in X.select_dtypes(include="number").columns
            if col not in self.columnas_h3_
        ]

        # Calcular correlaciones utilizando entrenamiento
        correlaciones = X[self.columnas_numericas_].corr().abs()

        # Obtener el triángulo superior de la matriz
        triangulo_superior = correlaciones.where(
            np.triu(
                np.ones(correlaciones.shape),
                k=1
            ).astype(bool)
        )

        # Identificar las variables que se eliminarán
        self.columnas_eliminar_ = [
            columna
            for columna in triangulo_superior.columns
            if (triangulo_superior[columna] > self.umbral).any()
        ]

        self.columnas_conservar_ = [
            columna
            for columna in X.columns
            if columna not in self.columnas_eliminar_
        ]

        return self

    def transform(self, X):
        return X[self.columnas_conservar_].copy()

# Opción para aplicar PCA
class AplicarPCA(BaseEstimator, TransformerMixin):
    """
    Reduce la dimensionalidad mediante PCA y conserva los indicadores H3.
    """

    def __init__(self, varianza=0.90):
        self.varianza = varianza

    def fit(self, X, y=None):
        # Separar los indicadores H3
        self.columnas_h3_ = [
            col for col in X.columns
            if col.endswith("_missing")
        ]

        self.columnas_pca_ = [
            col for col in X.select_dtypes(include="number").columns
            if col not in self.columnas_h3_
        ]

        # Ajustar PCA utilizando únicamente entrenamiento
        self.pca_ = PCA(n_components=self.varianza)

        self.pca_.fit(X[self.columnas_pca_])

        return self

    def transform(self, X):
        # Aplicar PCA a las variables continuas
        componentes = self.pca_.transform(
            X[self.columnas_pca_]
        )

        nombres_componentes = [
            f"PC{i + 1}" for i in range(componentes.shape[1])
        ]

        df_componentes = pd.DataFrame(
            componentes,
            columns=nombres_componentes,
            index=X.index
        )

        # Recuperar los indicadores H3 sin transformarlos
        df_h3 = X[self.columnas_h3_].copy()

        return pd.concat(
            [df_componentes, df_h3],
            axis=1
        )

# Construcción del pipeline completo
def crear_pipeline_caracteristicas(
    usar_h3=True,
    representacion_histogramas="original",
    usar_pca=False,
    umbral_correlacion=0.95,
    varianza_pca=0.90
):
    """
    Construye un pipeline configurable para preparar las características.

    Parámetros:
        usar_h3: incluir o no indicadores de ausencia.
        representacion_histogramas: "original" o "agregada".
        usar_pca: aplicar o no PCA.
        umbral_correlacion: umbral para eliminar variables correlacionadas.
        varianza_pca: varianza que se desea conservar con PCA.

    Devuelve:
        Pipeline de transformación de características.
    """

    pasos = [
        (
            "preparacion",
            PrepararCaracteristicas(
                usar_h3=usar_h3,
                representacion_histogramas=representacion_histogramas
            )
        ),
        (
            "transformacion",
            TransformarVariables()
        ),
        (
            "correlacion",
            EliminarCorrelacion(
                umbral=umbral_correlacion
            )
        )
    ]

    if usar_pca:
        pasos.append(
            (
                "pca",
                AplicarPCA(
                    varianza=varianza_pca
                )
            )
        )

    return Pipeline(pasos)