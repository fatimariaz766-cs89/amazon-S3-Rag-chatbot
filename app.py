import streamlit as st
import numpy as np
from google import genai
from docx import Document

st.title("Amazon S3 RAG Chatbot")
st.write("Amazon S3 ki notes ke bare mein sawal poocho")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

@st.cache_resource
def load():
    text = "\n".join(p.text for p in Document("notes.docx").paragraphs)
    chunks = [text[i:i+800] for i in range(0, len(text), 700)]
    def embed(t):
        r = client.models.embed_content(model="gemini-embedding-001", contents=t)
        return np.array(r.embeddings[0].values)
    return chunks, np.array([embed(c) for c in chunks]), embed

chunks, vectors, embed = load()

if "chat" not in st.session_state:
    st.session_state.chat = []

for role, msg in st.session_state.chat:
    st.chat_message(role).write(msg)

q = st.chat_input("Apna sawal likho...")
if q:
    st.chat_message("user").write(q)
    qv = embed(q)
    scores = vectors @ qv / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(qv))
    best = "\n".join(chunks[i] for i in scores.argsort()[-3:][::-1])
    ans = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"Sirf is maloomat se jawab do:\n{best}\n\nSawal: {q}"
    )
    st.chat_message("assistant").write(ans.text)
    st.session_state.chat.append(("user", q))
    st.session_state.chat.append(("assistant", ans.text))
