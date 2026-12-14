# API de predicción del APS con BentoML 1.4 (Persona C)
#
# Arranque, desde la carpeta bentoml/ y con el entorno virtual activado:
#     bentoml serve service:APS
#
# Sirve siempre el último modelo "aps_modelo" del Model Store. Las variables
# y el umbral salen de los metadatos del modelo, no están escritas aquí: así
# un modelo nuevo (por ejemplo, el del botón "Entrenar y publicar") se sirve
# sin tocar este fichero ni reiniciar, llamando a /recargar.

import sys
from pathlib import Path

import bentoml
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # el modelo guardado importa src/

from src.models import NOMBRE_MODELO_BENTO


def _valor(X, Z, col):
    """Valor original del camión (el que entendería un técnico); si la variable es
    derivada y no existe en la entrada, el valor ya preparado."""
    v = (X if col in X.columns else Z).iloc[0][col]
    return None if pd.isna(v) else float(v)


@bentoml.service
class APS:
    def __init__(self):
        self._cargar()

    def _cargar(self):
        ref = bentoml.models.get(f"{NOMBRE_MODELO_BENTO}:latest")
        self.modelo = ref.load_model()
        self.meta = ref.info.metadata
        self.tag = str(ref.tag)

    @bentoml.api
    def recargar(self) -> dict:
        """Pasa a servir el último modelo guardado, sin reiniciar la API."""
        self._cargar()
        return {"version": self.tag, "n_variables": len(self.meta["variables"])}

    @bentoml.api
    def version(self) -> dict:
        """Modelo que se está sirviendo y umbral de decisión."""
        return {"version": self.tag, "umbral": float(self.meta["umbral"]),
                "modelo": self.meta.get("modelo")}

    @bentoml.api
    def variables(self) -> list[str]:
        """Variables que el modelo desplegado espera recibir."""
        return list(self.meta["variables"])

    @bentoml.api
    def predecir(self, camiones: list[dict]) -> list[dict]:
        """
        Recibe una lista de camiones (un diccionario variable -> valor cada uno)
        y devuelve, por camión, la probabilidad de fallo del APS, si hay que
        revisarlo y el umbral usado. Una variable que falta o es null se trata
        como ausente (el pipeline la imputa), igual que en los datos originales.
        """
        esperadas = self.meta["variables"]
        desconocidas = {k for c in camiones for k in c} - set(esperadas)
        if desconocidas:
            raise bentoml.exceptions.InvalidArgument(
                f"Variables que el modelo no usa: {sorted(desconocidas)[:5]}. "
                f"Consulta /variables.")

        # Los valores ausentes llegan como null (None): se convierten en NaN
        X = pd.DataFrame(camiones).reindex(columns=esperadas).astype(float)
        probabilidad = self.modelo.predict_proba(X)[:, 1]
        umbral = float(self.meta["umbral"])
        return [{"probabilidad": float(p), "revisar": bool(p >= umbral), "umbral": umbral}
                for p in probabilidad]

    @bentoml.api
    def explicar(self, camion: dict, n: int = 10) -> dict:
        """
        Explica la predicción de UN camión con valores SHAP exactos de LightGBM
        (pred_contrib). Cada contribución está en escala log-odds: sumadas a
        "base" dan "total", y la probabilidad es sigmoide(total). Devuelve las
        n variables que más pesan y agrupa el resto en "resto".
        """
        esperadas = self.meta["variables"]
        desconocidas = set(camion) - set(esperadas)
        if desconocidas:
            raise bentoml.exceptions.InvalidArgument(
                f"Variables que el modelo no usa: {sorted(desconocidas)[:5]}. "
                f"Consulta /variables.")
        X = pd.DataFrame([camion]).reindex(columns=esperadas).astype(float)
        Z = self.modelo[:-1].transform(X)  # lo que ve LightGBM (variables ya preparadas)
        c = self.modelo[-1].predict(Z, pred_contrib=True)[0]  # última columna = valor base
        orden = sorted(range(len(Z.columns)), key=lambda i: -abs(c[i]))
        top = orden[:n]
        return {
            "base": float(c[-1]),
            "total": float(c.sum()),
            "contribuciones": [
                {"variable": Z.columns[i],
                 "valor": _valor(X, Z, Z.columns[i]),
                 "contribucion": float(c[i])} for i in top],
            "resto": float(sum(c[i] for i in orden[n:])),
        }
