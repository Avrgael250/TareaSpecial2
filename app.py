from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODELO_PATH = BASE_DIR / "modelo.pkl"
CSV_PATH = BASE_DIR / "datos" / "corpus_upq.csv"
UMBRAL_CONFIANZA = 0.15

MENSAJE_FALLBACK = (
    "No estoy seguro de haber entendido tu pregunta. Intenta reformularla con "
    "palabras como trámites, becas, carreras, horarios o contacto."
)


@st.cache_resource
def cargar_modelo():
    return joblib.load(MODELO_PATH)


@st.cache_data
def cargar_respuestas():
    datos = pd.read_csv(CSV_PATH).dropna(subset=["intencion", "respuesta"])
    datos["intencion"] = datos["intencion"].astype(str).str.strip()
    return datos.drop_duplicates("intencion").set_index("intencion")["respuesta"].to_dict()


def responder(pregunta, modelo, respuestas):
    texto = pregunta.strip().lower()
    if not texto:
        return MENSAJE_FALLBACK
    probabilidades = modelo.predict_proba([texto])[0]
    orden = probabilidades.argsort()[::-1]
    mejor = orden[0]
    intencion = modelo.classes_[mejor]
    if intencion == "fuera_de_tema":
        return MENSAJE_FALLBACK
    if probabilidades[mejor] >= UMBRAL_CONFIANZA:
        return respuestas.get(intencion, MENSAJE_FALLBACK)
    sugerencias = [
        modelo.classes_[i].replace("_", " ")
        for i in orden[:3]
        if modelo.classes_[i] != "fuera_de_tema"
    ][:2]
    return MENSAJE_FALLBACK + " ¿Quisiste preguntar sobre: " + " o ".join(sugerencias) + "?"


st.set_page_config(page_title="Asistente Virtual UPQ")
st.title("Asistente Oficial UPQ")
st.write("Pregúntame sobre trámites, becas, carreras, horarios o contacto.")

modelo = cargar_modelo()
respuestas = cargar_respuestas()

if "mensajes" not in st.session_state:
    st.session_state.mensajes = [
        {"rol": "assistant", "contenido": "Hola. Soy el asistente de la UPQ. ¿En qué te puedo ayudar?"}
    ]

for msg in st.session_state.mensajes:
    with st.chat_message(msg["rol"]):
        st.markdown(msg["contenido"])

if prompt := st.chat_input("Escribe tu pregunta aquí..."):
    st.session_state.mensajes.append({"rol": "user", "contenido": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    respuesta = responder(prompt, modelo, respuestas)
    st.session_state.mensajes.append({"rol": "assistant", "contenido": respuesta})
    with st.chat_message("assistant"):
        st.markdown(respuesta)