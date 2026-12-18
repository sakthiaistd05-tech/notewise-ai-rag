import streamlit as st
import faiss
import numpy as np
from google import genai
import time
import os

st.set_page_config(page_title="NoteWise AI - Smart Notes Assistant", page_icon="📚", layout="wide")

st.title("📚 NoteWise AI — Smart Notes Assistant")
st.caption("Upload or paste your study notes, ask questions, and get AI-powered summaries using RAG (FAISS + Gemini Embeddings + Gemini 2.5 Flash).")

# Sidebar for API Key & Settings
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Gemini API Key", type="password", help="Get your key from Google AI Studio")
    if api_key:
        os.environ["GEMINI_API_KEY"] = api_key
    top_k = st.slider("Top-K Chunks to Retrieve", min_value=1, max_value=5, value=3)
    st.markdown("---")
    st.markdown("**Tech Stack:** Python • FAISS • `gemini-embedding-001` • `gemini-3.5-flash-lite`")

def chunk_text(text, chunk_size=400, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

def get_embeddings(texts, client):
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts
    )
    embeddings = [e.values for e in result.embeddings]
    arr = np.array(embeddings, dtype=np.float32)
    faiss.normalize_L2(arr)
    return arr

# Upload or Paste Notes
uploaded_file = st.file_uploader("Upload study notes (.txt)", type=["txt"])
notes_text = ""
if uploaded_file is not None:
    notes_text = uploaded_file.read().decode("utf-8")
else:
    notes_text = st.text_area("Or paste your study notes here:", height=180, placeholder="Paste your lecture notes or textbook content here...")

if st.button("Build Knowledge Base"):
    if not api_key:
        st.warning("Please enter your Gemini API Key in the sidebar first.")
    elif not notes_text.strip():
        st.warning("Please upload a file or paste some notes first.")
    else:
        try:
            with st.spinner("Chunking notes and building FAISS index..."):
                client = genai.Client(api_key=api_key)
                chunks = chunk_text(notes_text)
                embeddings = get_embeddings(chunks, client)
                dimension = embeddings.shape[1]
                index = faiss.IndexFlatIP(dimension)
                index.add(embeddings)
                st.session_state["chunks"] = chunks
                st.session_state["index"] = index
                st.success(f"Indexed {len(chunks)} chunks successfully! Ready for questions.")
        except Exception as e:
            st.error(f"Error building knowledge base: {e}")

# Ask Questions / Summarize
if "index" in st.session_state:
    tab1, tab2 = st.tabs(["❓ Ask Questions", "📝 Generate Summary"])

    with tab1:
        query = st.text_input("Ask a question from your notes:")
        if st.button("Get Answer") and query.strip():
            if not api_key:
                st.warning("Please enter your Gemini API Key in the sidebar.")
            else:
                try:
                    client = genai.Client(api_key=api_key)
                    start_time = time.time()
                    q_emb = get_embeddings([query], client)
                    scores, indices = st.session_state["index"].search(q_emb, top_k)
                    latency_ms = (time.time() - start_time) * 1000

                    retrieved_chunks = [st.session_state["chunks"][i] for i in indices[0]]
                    context = "\n\n".join(retrieved_chunks)

                    st.markdown(f"**Retrieval Latency:** `{latency_ms:.1f} ms` | **Top Similarity:** `{scores[0][0]:.3f}`")

                    prompt = f"Answer the question strictly using the provided notes.\n\nNotes:\n{context}\n\nQuestion: {query}"
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=prompt,
                    )
                    st.subheader("Answer")
                    st.write(response.text)
                except Exception as e:
                    st.error(f"Gemini API Error: {e}")

    with tab2:
        if st.button("Summarize Notes"):
            if not api_key:
                st.warning("Please enter your Gemini API Key in the sidebar.")
            else:
                try:
                    client = genai.Client(api_key=api_key)
                    full_text = "\n\n".join(st.session_state["chunks"][:10])
                    prompt = f"Provide a concise summary and bulleted key points for the following study notes:\n\n{full_text}"
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=prompt,
                    )
                    st.subheader("Summary & Key Points")
                    st.write(response.text)
                except Exception as e:
                    st.error(f"Gemini API Error: {e}")