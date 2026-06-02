# 📄 PDF Chat — RAG-Based Document Assistant

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://rag-based-pdf-chat-abhqxyq7dsm27gvktamwbx.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-🦜-1C3C3C?style=for-the-badge)](https://langchain.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-orange?style=for-the-badge)](https://chromadb.com)
[![Groq](https://img.shields.io/badge/Groq-LLM-F55036?style=for-the-badge)](https://groq.com)

> Chat with your PDF documents using Retrieval Augmented Generation (RAG). Upload any PDF, ask questions, and get accurate answers with source citations — all powered by free, open-source tools.

🔗 **[Try it live →](https://rag-based-pdf-chat-abhqxyq7dsm27gvktamwbx.streamlit.app/)**

---

## ✨ Features

- 📂 **Upload multiple PDFs** — drag and drop any PDF into the sidebar
- 🔍 **Semantic search** — finds the most relevant chunks using vector similarity
- 🤖 **LLM-powered answers** — generates accurate, context-aware responses
- 📎 **Source citations** — shows exactly which file and page the answer came from
- 💾 **Persistent storage** — indexed documents are saved between sessions
- 🗑 **Clear and re-index** — easily reset and upload new documents

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| PDF Loading | LangChain + PyPDF |
| Embeddings | SentenceTransformers (`all-MiniLM-L6-v2`) |
| Vector Store | ChromaDB |
| LLM | Groq (`llama-3.1-8b-instant`) |
| Language | Python 3.13 |

---

## 🚀 How It Works

```
PDF Upload → Text Extraction → Chunking → Embedding → ChromaDB

Query → Embed Query → Similarity Search → Top K Chunks → Groq LLM → Answer
```

1. PDFs are loaded and split into overlapping chunks (1000 chars, 200 overlap)
2. Each chunk is embedded using `all-MiniLM-L6-v2` (384-dim vectors)
3. Embeddings are stored in ChromaDB with cosine similarity
4. At query time, the question is embedded and top-4 similar chunks are retrieved
5. Retrieved chunks + question are sent to Groq LLM for answer generation

---

## 🏃 Run Locally

```bash
# Clone the repo
git clone https://github.com/neharam27/RAG-BASED-PDF-CHAT.git
cd RAG-BASED-PDF-CHAT

# Install dependencies
uv add streamlit langchain-community langchain-text-splitters langchain-groq sentence-transformers chromadb pypdf scikit-learn

# Add your Groq API key
mkdir .streamlit
echo 'GROQ_API_KEY = "your_key_here"' > .streamlit/secrets.toml

# Run
uv run streamlit run app.py
```

---

## 📁 Project Structure

```
rag_app/
├── app.py              # Streamlit UI
├── requirements.txt
└── src/
    ├── pdf_loader.py   # PDF loading & chunking
    ├── embedder.py     # SentenceTransformer embeddings
    ├── vectorstore.py  # ChromaDB vector store
    ├── retriever.py    # RAG retrieval logic
    └── llm.py          # Groq LLM integration
```

---

## 👩‍💻 Built By

**Neha Ramachandran** — 2nd year B.Tech CSE @ VIT Chennai

[![GitHub](https://img.shields.io/badge/GitHub-neharam27-181717?style=flat&logo=github)](https://github.com/neharam27)
