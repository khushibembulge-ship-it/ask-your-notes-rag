import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
import numpy as np
from pypdf import PdfReader
import streamlit as st

load_dotenv(override=True)

st.set_page_config(page_title="Ask Your Notes (RAG)", page_icon="📚")
st.title("Ask Your Notes (RAG)")
st.write("Upload your semester PDFs and ask questions based only on your notes.")


def split_into_chunks(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def get_embedding(client, text):
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return np.array(result.embeddings[0].values, dtype=np.float32)


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


uploaded_file = st.file_uploader("Upload a semester PDF", type=["pdf"])
question = st.text_input("Ask a question about your notes:")

if st.button("Ask Notes"):
    if not os.getenv("GEMINI_API_KEY"):
        st.error("API key is missing. Add GEMINI_API_KEY to your .env file and restart.")
    elif not uploaded_file:
        st.warning("Please upload a PDF file first.")
    elif not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with st.spinner("Reading PDF, creating embeddings, and searching..."):
                reader = PdfReader(uploaded_file)
                full_text = "\n".join(page.extract_text() or "" for page in reader.pages)

                if not full_text.strip():
                    st.warning("Could not extract any text from this PDF.")
                    st.stop()

                chunks = split_into_chunks(full_text)
                client = genai.Client()

                # Create embeddings for each chunk and for the question
                chunk_embeddings = [get_embedding(client, c) for c in chunks]
                q_embedding = get_embedding(client, question)

                # Find the most similar chunk
                scores = [cosine_similarity(q_embedding, ce) for ce in chunk_embeddings]
                best_idx = int(np.argmax(scores))
                best_score = scores[best_idx]
                best_chunk = chunks[best_idx]

                # Stretch: Polite fallback if nothing matches closely
                if best_score < 0.35:
                    st.info("Not found in your notes.")
                else:
                    prompt = (
                        "Answer the student's question using ONLY the context below. "
                        "If the answer is not in the context, reply exactly: "
                        "'Not found in your notes.'\n\n"
                        f"Context (Chunk {best_idx + 1}):\n{best_chunk}\n\n"
                        f"Question: {question}"
                    )
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=prompt,
                        config=types.GenerateContentConfig(temperature=0.0),
                    )

                    st.subheader("Answer")
                    st.markdown(response.text)

                    st.subheader(f"Source: Chunk {best_idx + 1} (similarity: {best_score:.2f})")
                    st.caption(best_chunk)

        except Exception as e:
            st.error(f"Error: {e}")