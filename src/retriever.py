from typing import List, Dict, Any
from src.vectorstore import VectorStore
from src.embedder import EmbeddingManager


class RAGRetriever:
    """Retrieves relevant document chunks for a query."""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.vector_store.count() == 0:
            return []

        query_embedding = self.embedding_manager.generate_embeddings([query])[0]
        results = self.vector_store.query(query_embedding, top_k=top_k)

        retrieved_docs = []
        if results['documents'] and results['documents'][0]:
            for doc_id, document, metadata, distance in zip(
                results['ids'][0],
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            ):
                similarity_score = 1 - (distance / 2)
                retrieved_docs.append({
                    'id': doc_id,
                    'content': document,
                    'metadata': metadata,
                    'similarity_score': round(similarity_score, 3),
                    'source_file': metadata.get('source_file', 'Unknown'),
                    'page': metadata.get('page', 'N/A'),
                })

        return retrieved_docs
