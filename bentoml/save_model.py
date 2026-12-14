# Registra el modelo final en el Model Store de BentoML (Persona C)
#
# Uso, desde la raíz del proyecto y con el entorno virtual activado:
#     python bentoml/save_model.py
#
# Carga models/modelo_lgbm.joblib (lo genera el notebook de B) y los datos de
# models/modelo_lgbm.json (el notebook de C añade ahí el umbral elegido).
# Usa la misma función que el botón "Entrenar y publicar" de la app, así que
# el servicio recibe los mismos metadatos: variables, n_variables y umbral.
# Si la API está arrancada, le pide además que recargue el modelo.

import json
import sys
from pathlib import Path

import joblib

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))  # el .joblib necesita poder importar src/

from src.models import publicar_en_bentoml

meta = json.loads((RAIZ / "models" / "modelo_lgbm.json").read_text(encoding="utf-8"))
if "umbral" not in meta:
    sys.exit("Falta 'umbral' en models/modelo_lgbm.json: ejecuta antes "
             "notebook/APS_Scania_C_decision.ipynb")

modelo = joblib.load(RAIZ / "models" / "modelo_lgbm.joblib")
variables = meta.pop("variables_entrada")

etiqueta, mensaje = publicar_en_bentoml(modelo, variables, meta)
print("Modelo registrado:", etiqueta)
print(mensaje)
