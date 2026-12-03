
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from config import (
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    HR_POLICY_DIR,
    IT_POLICY_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


def load_documents():
    """Load Markdown files from the HR and IT policy folders."""

    documents = []

    folders = {
        HR_POLICY_DIR: "HR",
        IT_POLICY_DIR: "IT",
    }

    for folder, category in folders.items():
        for file_path in folder.glob("*.md"):
            text = file_path.read_text(encoding="utf-8")

            if text.strip():
                documents.append({
                    "text": text,
                    "source": file_path.name,
                    "category": category,
                })

    return documents


def split_into_chunks(text):
    """Split document text into overlapping character chunks."""

    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def ingest():
    """Generate embeddings and store document chunks in ChromaDB."""

    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Loading policy documents...")
    documents = load_documents()

    if not documents:
        print("No Markdown documents found.")
        return

    all_chunks = []
    all_metadata = []
    all_ids = []

    for document in documents:
        chunks = split_into_chunks(document["text"])

        for index, chunk in enumerate(chunks):
            all_chunks.append(chunk)

            all_metadata.append({
                "source": document["source"],
                "category": document["category"],
                "chunk_index": index,
            })

            chunk_id = (
                f"{document['category']}_"
                f"{Path(document['source']).stem}_{index}"
            )

            all_ids.append(chunk_id)

    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks created: {len(all_chunks)}")

    print("Generating embeddings...")
    embeddings = model.encode(
        all_chunks,
        normalize_embeddings=True
    ).tolist()

    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_DIR)
    )

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadata,
    )

    print("\nIngestion completed successfully!")
    print(f"Total chunks stored: {collection.count()}")


if __name__ == "__main__":
    ingest()
