import streamlit as st
import requests
import json
import uuid

st.set_page_config(page_title="GrantsBot", page_icon="🤖")

st.title("🤖 GrantsBot")
st.write("Fråga mig om forskningsbidrag och regler (Vinnova, Energimyndigheten m.m.)")

# 🔒 Persistent session-id (används för Redis-kontext)
if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid.uuid4())

session_id = st.session_state["session_id"]

# Initiera chatthistorik i Streamlit
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Visa tidigare meddelanden
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Hantera användarens inmatning
if prompt := st.chat_input("Ställ en fråga..."):
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Assistant-svar (streaming)
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""

        # 🔥 Skicka med persistent session_id till backend
        with requests.post(
            "http://127.0.0.1:8000/api/chat/stream",
            json={
                "message": prompt,
                "session_id": session_id,  # ✅ skickas alltid
            },
            stream=True,
        ) as r:
            for line in r.iter_lines():
                if line and line.startswith(b"data: "):
                    data = json.loads(line.decode("utf-8")[6:])
                    token = data.get("token", "")
                    if token:
                        full_response += token
                        message_placeholder.markdown(full_response + "▌")
        message_placeholder.markdown(full_response)

    st.session_state["messages"].append({"role": "assistant", "content": full_response})