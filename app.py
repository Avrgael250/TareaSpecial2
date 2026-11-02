import streamlit as st

st.set_page_config(page_title="Asistente Virtual UPQ")
st.title("Asistente Oficial UPQ")
st.write("Pregúntame sobre trámites, becas, carreras, horarios o contacto.")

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

    respuesta = "Respuesta temporal: interfaz funcionando."
    st.session_state.mensajes.append({"rol": "assistant", "contenido": respuesta})
    with st.chat_message("assistant"):
        st.markdown(respuesta)