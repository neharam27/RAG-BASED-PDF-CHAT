import os
import tempfile
from pathlib import Path
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf(file_path: str) -> List:
    """Load a single PDF file and return documents."""
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    for doc in documents:
        doc.metadata['source_file'] = Path(file_path).name
        doc.metadata['file_type'] = 'pdf'
    return documents


def load_pdf_from_bytes(file_bytes: bytes, filename: str) -> List:
    """Load PDF from bytes (for Streamlit uploaded files)."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        documents = load_pdf(tmp_path)
        for doc in documents:
            doc.metadata['source_file'] = filename
        return documents
    finally:
        os.unlink(tmp_path)


def split_documents(documents: List, chunk_size: int = 1000, chunk_overlap: int = 200) -> List:
    """Split documents into smaller chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    return text_splitter.split_documents(documents)
