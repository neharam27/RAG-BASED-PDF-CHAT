from typing import List, Dict, Any
from langchain_groq import ChatGroq


def build_llm(api_key: str, model_name: str = "llama-3.1-8b-instant"):
    """Initialize the Groq LLM."""
    return ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=0.1,
        max_tokens=1024
    )


def generate_answer(llm, query: str, retrieved_docs: List[Dict[str, Any]]) -> str:
    """Generate an answer using retrieved context."""
    if not retrieved_docs:
        return "I couldn't find relevant information in the uploaded documents to answer your question."

    context = "\n\n---\n\n".join([
        f"[Source: {doc['source_file']}, Page: {doc['page']}]\n{doc['content']}"
        for doc in retrieved_docs
    ])

    prompt = f"""You are a helpful assistant that answers questions based strictly on the provided document context.
If the answer is not in the context, say "I don't have enough information in the documents to answer this."

Context from documents:
{context}

Question: {query}

Answer:"""

    response = llm.invoke(prompt)
    return response.content
