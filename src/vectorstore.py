import os
import uuid
import numpy as np
import chromadb
from typing import List, Dict, Any


class VectorStore:
    """ChromaDB-backed vector store for PDF documents."""

    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = "./data/vector_store"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self):
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "description": "PDF document embeddings for RAG",
                "hnsw:space": "cosine"
            }
        )

    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        """Add documents and embeddings to the vector store."""
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")

        ids, metadatas, documents_text, embeddings_list = [], [], [], []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)

            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)

            documents_text.append(doc.page_content)
            embeddings_list.append(embedding.tolist())

        self.collection.add(
            ids=ids,
            embeddings=embeddings_list,
            metadatas=metadatas,
            documents=documents_text
        )

    def count(self) -> int:
        return self.collection.count()

    def get_indexed_files(self) -> List[str]:
        """Return list of unique filenames already indexed."""
        if self.collection.count() == 0:
            return []
        results = self.collection.get(include=["metadatas"])
        files = set()
        for meta in results["metadatas"]:
            if "source_file" in meta:
                files.add(meta["source_file"])
        return list(files)

    def delete_collection(self):
        """Wipe the entire collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def query(self, query_embedding: np.ndarray, top_k: int = 5) -> Dict:
        return self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.collection.count())
        )
