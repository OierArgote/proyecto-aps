# proyecto-aps

Proyecto final – APS Failure at Scania Trucks.

## 1. Dataset

El proyecto utiliza el conjunto de datos **APS Failure at Scania Trucks**, publicado por Scania CV AB y disponible en el [UCI Machine Learning Repository](https://doi.org/10.24432/C51S51).

El dataset contiene datos reales de camiones Scania relacionados con el sistema de presión de aire Air Pressure System — APS. El objetivo es identificar si un fallo detectado en un camión corresponde a un componente del sistema APS o a otro componente.

Se proporcionan dos conjuntos de datos en formato CSV:

- **Training:** 60.000 registros.
- **Test:** 16.000 registros.

Cada registro contiene una variable objetivo, `class`, con dos categorías:

- `pos`: fallo de un componente del APS.
- `neg`: fallo de un componente ajeno al APS.

El conjunto original contiene 170 variables predictoras numéricas, además de la variable objetivo. Durante el preprocesamiento se elimina la variable `cd_000`, por lo que se trabaja con 169 variables predictoras.

Las variables incluyen contadores individuales e intervalos correspondientes a histogramas. Están anonimizadas por motivos de propiedad industrial.

### Descarga y ubicación de los archivos

1. Acceder al [conjunto de datos en UCI Machine Learning Repository](https://doi.org/10.24432/C51S51).
2. Descargar y descomprimir los archivos.
3. Localizar los CSV de entrenamiento y prueba.
4. Copiar ambos archivos en la carpeta `data/` del proyecto.

La estructura esperada es:

```text
proyecto-aps/
├── data/
│   ├── aps_failure_training_set.csv
│   ├── aps_failure_test_set.csv
│   └── aps_failure_description.txt
```

La aplicación utiliza por defecto la carpeta `data/`. También es posible indicar otra ubicación mediante la variable de entorno `APS_DATA_DIR`.

## 2. Estructura del proyecto

```text
proyecto-aps/
│
├── notebook/
│   └── APS_Scania.ipynb
│
├── src/
│   ├── data.py
│   ├── features.py
│   ├── models.py
│   └── cost.py
│
├── app/
│   ├── Inicio.py
│   └── pages/
│
├── bentoml/
│   ├── save_model.py
│   ├── service.py
│   └── bentofile.yaml
│
├── models/
│
├── requirements.txt
│
└── README.md
```

## 3. Requisitos e instalación

Se necesita tener instalado **Python 3.12** para ejecutar el proyecto.

Se recomienda crear un entorno virtual para instalar las dependencias de forma aislada.

Desde la carpeta principal del proyecto, ejecutar:

```bash
python -m venv .venv
```

### Activación del entorno virtual

**Windows – PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows – CMD:**

```cmd
.venv\Scripts\activate.bat
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### Instalación de dependencias

Con el entorno virtual activado, instalar las dependencias incluidas en `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

## 4. Ejecución del proyecto

### Notebook

El notebook principal se encuentra en la carpeta `notebook/`, con el nombre `APS_Scania.ipynb`. Reúne las tres partes del proyecto: datos y características (A), modelado (B) y decisión de coste (C).

Tarda unos 5 minutos en ejecutarse. Los experimentos más largos de la parte B se cargan ya calculados de `notebook/resultados_B/`; para recalcularlos hay que poner `MODO_RAPIDO = False` en la sección B.0 (unos 30 minutos más).

**Ejecución en Google Colab:**

1. Abrir el notebook desde Google Colab.
2. Ejecutar las celdas en orden.
3. Los datos se buscan en `MyDrive/proyecto-aps/data`. Si no están ahí, el notebook pide subir los archivos `aps_failure_training_set.csv` y `aps_failure_test_set.csv` desde el ordenador.

**Ejecución local:**

1. Abrir el notebook desde el entorno local.
2. Comprobar que los dos archivos CSV están en la carpeta `data/` del proyecto.
3. Ejecutar las celdas en orden.

### Aplicación Streamlit

La aplicación permite visualizar e interactuar con los resultados del proyecto.

Desde la carpeta principal del proyecto, con el entorno virtual activado, ejecutar:

```bash
streamlit run app/Inicio.py
```

La aplicación se abrirá en el navegador, desde donde se podrá acceder a sus distintas funcionalidades.

### API BentoML

BentoML permite desplegar el modelo de predicción del proyecto mediante una API.

**Requisitos previos**

Antes de iniciar el servicio, deben estar disponibles los siguientes archivos:

- `models/modelo_lgbm.joblib`: modelo LightGBM entrenado.
- `models/modelo_lgbm.json`: metadatos del modelo, incluyendo las variables de entrada y el umbral de decisión.

Estos archivos deben haberse generado previamente mediante los notebooks correspondientes.

**Paso 1. Registrar el modelo**

Desde la carpeta principal del proyecto, con el entorno virtual activado, ejecutar una sola vez:

```bash
python bentoml/save_model.py
```

Este comando registra el modelo en el Model Store de BentoML.

**Paso 2. Iniciar el servicio BentoML**

Abrir una primera terminal, situarse en la carpeta `bentoml/` y ejecutar:

```bash
cd bentoml
bentoml serve service:APS
```

El servicio quedará disponible para recibir peticiones de predicción y explicación.

**Paso 3. Iniciar la aplicación Streamlit**

Abrir una segunda terminal, situarse en la carpeta principal del proyecto, activar el entorno virtual y ejecutar:

```bash
streamlit run app/Inicio.py
```

De esta forma, el servicio BentoML y la aplicación Streamlit funcionarán simultáneamente.