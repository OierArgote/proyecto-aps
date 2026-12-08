import streamlit as st

st.set_page_config(
    page_title="APS Failure at Scania Trucks",
    layout="wide"
)

st.title("APS Failure at Scania Trucks")

st.write(
    """
    Aplicación para explorar los datos del sistema APS
    de camiones Scania y analizar las características
    utilizadas para la detección de fallos.
    """
)