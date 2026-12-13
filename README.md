# proyecto-aps
Proyecto final – APS Failure at Scania Trucks
1. Dataset

El proyecto utiliza el conjunto de datos APS Failure at Scania Trucks, publicado por Scania CV AB y disponible en el repositorio UCI Machine Learning Repository.

El dataset contiene datos reales de camiones Scania relacionados con el sistema de presión de aire Air Pressure System — APS. El objetivo es identificar si un fallo detectado en un camión corresponde a un componente del sistema APS o a otro componente.

Se proporcionan dos conjuntos de datos en formato CSV:
    training: 60.000 registros.
    test: 16.000 registros.
Cada registro contiene una variable objetivo, class, con dos categorías:
    pos: fallo de un componente del APS.
    neg: fallo de un componente ajeno al APS.
El conjunto de entrenamiento contiene 170 variables predictoras numéricas. Estas incluyen contadores individuales e intervalos correspondientes a histogramas. Las variables están anonimizadas por motivos de propiedad industrial.

[APS Failure at Scania Trucks – UCI Machine Learning Repository](https://doi.org/10.24432/C51S51)

Instrucciones de descarga y ubicación de los archivos:
    Acceder al enlace del conjunto de datos en UCI Machine Learning Repository.
    Descargar los archivos del conjunto de datos.
    Descomprimir los archivos y localizar los CSV de entrenamiento y prueba, junto con el archivo de documentación.
    Colocar los archivos en la carpeta del proyecto, manteniendo sus nombres originales.

La estructura esperada es:
proyecto-aps/
├── data/
│   ├── aps_failure_training_set.csv
│   ├── aps_failure_test_set.csv
│   └── documentation.txt


2. Estructura del proyecto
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
3. Requisitos e instalación

Se necesita tener instalado Python 3.12 para ejecutar el proyecto.
Se recomienda crear un entorno virtual para instalar las dependencias del proyecto de forma aislada. Para ello, abrir la terminal o consola y situarse en la carpeta proyecto-aps y ejecutar: 

python -m venv .venv

Activar el entorno virtual:
Windows:

.venv\Scripts\activate
Linux / macOS:

source .venv/bin/activate

Instalación de dependencias
Con el entorno virtual activado, instalar las dependencias incluidas en el archivo requirements.txt:

pip install -r requirements.txt

4. Ejecución del proyecto
Notebook
El notebook principal del proyecto se encuentra en la carpeta notebook, con el nombre APS_Scania.ipynb.
Para ejecutarlo:
    Abrir Google Colab.
    Subir el archivo APS_Scania.ipynb o abrirlo desde el repositorio.
    Comprobar que los archivos del dataset están disponibles en la ubicación esperada por el código.
    Ejecutar las celdas del notebook en orden.
Aplicación Streamlit
La aplicación permite visualizar e interactuar con los resultados del proyecto.
Para iniciar la aplicación, abrir una terminal en la carpeta principal del proyecto, con el entorno virtual activado, y ejecutar:

streamlit run app/Inicio.py

La aplicación se abrirá en el navegador, desde donde se podrá acceder a sus distintas funcionalidades.

API BentoML
(Pendiente)

