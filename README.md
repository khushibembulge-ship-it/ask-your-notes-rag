# Ask Your Notes (RAG)

A Python and Streamlit Retrieval-Augmented Generation (RAG) web application powered by the Google Gemini API (`gemini-embedding-001` and `gemini-3.5-flash-lite`). Students can upload their semester syllabus or notes PDFs, ask questions, and receive answers grounded strictly in the retrieved text—along with the exact source chunk and similarity score.

## Live Demo
- **Project Overview Page:** [https://khushibembulge-ship-it.github.io/ask-your-notes-rag/](https://khushibembulge-ship-it.github.io/ask-your-notes-rag/)
- **Source Code:** [https://github.com/khushibembulge-ship-it/ask-your-notes-rag](https://github.com/khushibembulge-ship-it/ask-your-notes-rag)

*(Note: The interactive Streamlit app runs locally with your own Gemini API key stored safely in `.env`.)*

## Features
- **PDF Text Extraction & Chunking:** Reads uploaded semester PDFs using `pypdf` and splits the text into overlapping chunks (500 characters per chunk, 100-character overlap) to preserve context across boundaries.
- **Embeddings & Semantic Search:** Generates vector embeddings using `gemini-embedding-001` and computes NumPy cosine similarity to retrieve the most relevant chunk for any question.
- **Grounded Answers + Source Citation:** Sends only the retrieved chunk to `gemini-3.5-flash-lite` (`temperature=0.0`) so answers stay strictly grounded in your notes, and displays `Source: Chunk X` with the exact similarity score underneath.
- **Out-of-Scope Fallback (Stretch):** Automatically replies `"Not found in your notes."` when the highest similarity score falls below the threshold (`0.35`) or the answer is not present in the retrieved context.
- **Secure API Key Handling:** Loads `GEMINI_API_KEY` from a local `.env` file via `python-dotenv`. `.env` is ignored through `.gitignore` and documented using `.env.example` so no secrets are ever pushed to GitHub.

## Tech Stack
- **Language:** Python
- **Frontend:** Streamlit
- **AI SDK:** Google GenAI (`google-genai`)
- **Models:** `gemini-embedding-001` (embeddings) & `gemini-3.5-flash-lite` (generation)
- **Libraries:** `pypdf`, `numpy`, `python-dotenv`

## Project Structure
```text
ask-your-notes-rag/
├── app.py              # Main Streamlit RAG application
├── index.html          # GitHub Pages landing page
├── requirements.txt    # Python dependencies
├── .env.example        # Template for GEMINI_API_KEY
├── .gitignore          # Ensures .env secrets are never committed
└── README.md           # Project documentation
