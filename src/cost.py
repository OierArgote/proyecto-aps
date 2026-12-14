# Coste del reto y elección del umbral (Persona C)
#
# Única fuente de los costes del problema. La usan src/models.py, el notebook
# y las páginas "Coste y umbral" y "Predicción" de la app.

import numpy as np
from sklearn.metrics import confusion_matrix

# Revisar un camión sano (FP) cuesta 10; no detectar un fallo del APS (FN), 500
COSTE_FP = 10
COSTE_FN = 500

# Peso de la clase positiva "según el coste": un FN pesa 50 veces un FP
PESO_COSTE = COSTE_FN / COSTE_FP

# Referencias sobre el conjunto de test (16.000 camiones, 375 fallos)
COSTE_SIN_MODELO = 187_500   # no revisar ningún camión: 375 x 500
COSTE_GANADOR = 9_920        # mejor resultado del reto IDA 2016

# Umbral fijo con el que se compara el umbral optimizado (H4)
UMBRAL_REFERENCIA = 0.02


def coste_total(y_true, y_pred):
    """Coste del reto: 10 x FP + 500 x FN."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(COSTE_FP * fp + COSTE_FN * fn)


def costes_por_umbral(y_true, proba, umbrales=None):
    """Coste para cada umbral de la rejilla. Devuelve (umbrales, costes)."""
    if umbrales is None:
        umbrales = np.linspace(0.001, 0.999, 999)
    umbrales = np.asarray(umbrales)

    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pos = np.sort(proba[y_true == 1])
    neg = np.sort(proba[y_true != 1])

    fn = np.searchsorted(pos, umbrales, side="left")              # fallos con p < u
    fp = len(neg) - np.searchsorted(neg, umbrales, side="left")   # sanos con p >= u
    return umbrales, COSTE_FP * fp + COSTE_FN * fn


def umbral_optimo(y_true, proba, umbrales=None):
    """Devuelve (umbral, coste) que minimiza el coste sobre la rejilla."""
    umbrales, costes = costes_por_umbral(y_true, proba, umbrales)
    i = int(np.argmin(costes))
    return float(umbrales[i]), int(costes[i])


if __name__ == "__main__":
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.4, 0.9])
    assert coste_total(y, p >= 0.5) == 10 + 500          # 1 FP, 1 FN
    assert umbral_optimo(y, p, [0.15, 0.3, 0.5]) == (0.3, 10)
    u, c = costes_por_umbral(y, p)
    assert c[-1] == 1000 and c[0] == 30                   # 0.999: 2 FN; 0.001: 3 FP
    print("cost.py OK")
