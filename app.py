from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODELO_PATH = BASE_DIR / "modelo.pkl"
CSV_PATH = BASE_DIR / "datos" / "corpus_upq.csv"
UMBRAL_CONFIANZA = 0.25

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

if "modo_oscuro" not in st.session_state:
    st.session_state.modo_oscuro = False

col_titulo, col_tema = st.columns([4, 1])
with col_titulo:
    st.title("Asistente Oficial UPQ")
with col_tema:
    texto_boton = "Modo Claro" if st.session_state.modo_oscuro else "Modo Oscuro"
    if st.button(texto_boton, use_container_width=True):
        st.session_state.modo_oscuro = not st.session_state.modo_oscuro
        st.rerun()

if st.session_state.modo_oscuro:
    fondo = "#0E1117"
    texto_color = "#FAFAFA"
    caja_fondo = "#1E222B"
    boton_fondo = "#262730"
    boton_borde = "#4A4E59"
    boton_hover = "#363945"
    input_fondo = "#1E222B"
    input_borde = "#4A4E59"
    franja_roja = "rgba(200, 16, 46, 0.25)"
    franja_azul = "rgba(30, 80, 180, 0.25)"
else:
    fondo = "#FFFFFF"
    texto_color = "#0B2265"
    caja_fondo = "#F0F2F6"
    boton_fondo = "#FFFFFF"
    boton_borde = "#C8102E"
    boton_hover = "#F0F2F6"
    input_fondo = "#FFFFFF"
    input_borde = "#C8102E"
    franja_roja = "rgba(200, 16, 46, 0.35)"
    franja_azul = "rgba(11, 34, 101, 0.35)"

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {fondo};
        background-image: linear-gradient(
            150deg,
            transparent 0%,
            transparent 8%,
            {franja_roja} 8%,
            {franja_roja} 14%,
            transparent 14%,
            transparent 32.5%,
            {franja_azul} 32.5%,
            {franja_azul} 38.5%,
            transparent 38.5%,
            transparent 55.5%,
            {franja_azul} 55.5%,
            {franja_azul} 61.5%,
            transparent 61.5%,
            transparent 84%,
            {franja_roja} 84%,
            {franja_roja} 90%,
            transparent 90%,
            transparent 100%
        );
        background-attachment: fixed;
    }}
    [data-testid="stHeader"] {{
        background: transparent !important;
    }}
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottom"] > div > div {{
        background-color: {fondo} !important;
        background: {fondo} !important;
    }}
    [data-testid="stChatInput"] > div {{
        background-color: {input_fondo} !important;
        border: 1px solid {input_borde} !important;
    }}
    [data-testid="stChatInput"] textarea {{
        color: {texto_color} !important;
        -webkit-text-fill-color: {texto_color} !important;
    }}
    [data-testid="stChatInput"] textarea::placeholder {{
        color: {texto_color} !important;
        opacity: 0.6 !important;
    }}
    .stButton > button {{
        background-color: {boton_fondo} !important;
        border: 1px solid {boton_borde} !important;
        color: {texto_color} !important;
    }}
    .stButton > button:hover {{
        background-color: {boton_hover} !important;
        border-color: {boton_borde} !important;
    }}
    .stButton > button p, .stButton > button span {{
        color: {texto_color} !important;
    }}
    .stApp h1, .stApp p, .stApp span, .stApp div {{
        color: {texto_color};
    }}
    [data-testid="stChatMessage"] {{
        background-color: {caja_fondo};
        border-radius: 10px;
        padding: 10px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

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