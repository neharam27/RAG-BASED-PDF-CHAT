# 📄 PDF Chat — RAG App

Chat with your PDF documents using RAG (Retrieval Augmented Generation).

## Setup

1. Install dependencies:
```bash
uv add streamlit langchain-community langchain-text-splitters langchain-groq sentence-transformers chromadb pypdf numpy scikit-learn
```

2. Run the app:
```bash
streamlit run app.py
```

3. Open your browser at `http://localhost:8501`

## How to use

1. Enter your **Groq API key** in the sidebar (free at console.groq.com)
2. **Upload PDFs** using the file uploader
3. Click **"Index PDFs"** to process them
4. **Ask questions** in the chat!

## Project structure

```
rag_app/
├── app.py              # Streamlit UI
├── requirements.txt
└── src/
    ├── pdf_loader.py   # PDF loading & splitting
    ├── embedder.py     # SentenceTransformer embeddings
    ├── vectorstore.py  # ChromaDB vector store
    ├── retriever.py    # RAG retrieval
    └── llm.py          # Groq LLM integration
```
