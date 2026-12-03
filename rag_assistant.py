
import chromadb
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


embedding_model = SentenceTransformer(EMBEDDING_MODEL)


chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DB_DIR)
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)


if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Check your .env file.")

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
        distance = results["distances"][0][i]

        retrieved_chunks.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": distance,
        })

    return retrieved_chunks


def answer(query, k=TOP_K):
    """Generate a cited answer using retrieved policy information."""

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

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": "Answer only from the supplied policy context."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    question = input("Ask an HR or IT policy question: ")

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

    print("\nGenerating answer...\n")
    print(answer(question))
