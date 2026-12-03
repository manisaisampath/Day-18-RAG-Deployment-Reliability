
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from groq import Groq

from config import (
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    TOP_K,
    MAX_COSINE_DISTANCE,
)

from retry_handler import call_groq_with_retry


# Load Day 18 fallback configuration
BASE_DIR = Path(__file__).resolve().parent
DAY18_ENV = BASE_DIR / "Day_18_A10" / ".env"

load_dotenv(DAY18_ENV, override=False)

FALLBACK_MODEL = os.getenv(
    "GROQ_FALLBACK_MODEL",
    "qwen/qwen3.8-27b"
)


# Initialize embedding model
embedding_model = SentenceTransformer(EMBEDDING_MODEL)


# Connect to persistent ChromaDB
chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DB_DIR)
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)


# Initialize Groq client
if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Check the Day 12 .env file."
    )

groq_client = Groq(api_key=GROQ_API_KEY)


def retrieve(query, k=TOP_K):
    """Retrieve relevant document chunks from ChromaDB."""

    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = []

    for i in range(len(results["documents"][0])):
        retrieved_chunks.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
        })

    return retrieved_chunks


def answer(query, k=TOP_K):
    """Generate a cited answer with retry and fallback support."""

    chunks = retrieve(query, k=k)

    relevant_chunks = [
        chunk for chunk in chunks
        if chunk["distance"] <= MAX_COSINE_DISTANCE
    ]

    if not relevant_chunks:
        return (
            "I don't know based on the available documents. "
            "No sufficiently relevant policy information was found."
        )

    context_parts = []

    for index, chunk in enumerate(relevant_chunks, start=1):
        source = chunk["metadata"]["source"]
        category = chunk["metadata"]["category"]
        chunk_index = chunk["metadata"]["chunk_index"]

        context_parts.append(
            f"[Source {index}: {source}, "
            f"Category: {category}, Chunk: {chunk_index}]\n"
            f"{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are an HR and IT policy assistant.

Answer the user's question using ONLY the provided context.

Rules:
1. Do not use outside knowledge.
2. Do not invent or assume policy rules.
3. Cite every factual policy claim using the source
   label provided in the context, such as [Source 1].
4. If the context does not contain enough information,
   clearly say that you do not know based on the
   available documents.
5. If sources conflict, mention the conflict instead
   of choosing one.
6. Keep the answer clear and concise.

CONTEXT:
{context}

USER QUESTION:
{query}

ANSWER:
"""

    messages = [
        {
            "role": "system",
            "content": "Answer only from the supplied policy context."
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    # Try primary model
    try:
        print("Trying primary model:", GROQ_MODEL)

        response = call_groq_with_retry(
            groq_client,
            GROQ_MODEL,
            messages
        )

        print("Primary model succeeded.")

        return response.choices[0].message.content

    except Exception as primary_error:

        print("Primary model failed:", primary_error)
        print("Switching to fallback model:", FALLBACK_MODEL)

    # Try fallback model
    try:
        response = call_groq_with_retry(
            groq_client,
            FALLBACK_MODEL,
            messages
        )

        print("Fallback model succeeded.")

        return response.choices[0].message.content

    except Exception as fallback_error:

        print("Fallback model failed:", fallback_error)

        return (
            "The AI assistant is temporarily unavailable. "
            "Both the primary and fallback models failed. "
            "Please try again later."
        )


if __name__ == "__main__":

    question = input(
        "Ask an HR or IT policy question: "
    )

    print("\nSearching policy documents...\n")

    chunks = retrieve(question)

    print("Retrieved chunks and cosine distances:")

    for chunk in chunks:
        print(
            f"\nSource: {chunk['metadata']['source']}"
            f"\nCategory: {chunk['metadata']['category']}"
            f"\nChunk: {chunk['metadata']['chunk_index']}"
            f"\nCosine distance: {chunk['distance']:.4f}"
        )

    print("\nGenerating answer with retry and fallback...\n")

    print(answer(question))
