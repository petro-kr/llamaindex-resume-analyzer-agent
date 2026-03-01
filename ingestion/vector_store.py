import os

# Disable Chroma telemetry to avoid noisy logs during local development and CI.
# Multiple flags are set for compatibility across Chroma versions.
os.environ.setdefault("CHROMA_TELEMETRY_DISABLED", "1")
os.environ.setdefault("CHROMADB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore


def create_vector_store(path: str = "./chroma_db"):
    """
    Create (or attach to) a persistent Chroma collection and wrap it
    into a LlamaIndex ChromaVectorStore.
    """
    client = chromadb.PersistentClient(path=path)
    collection = client.get_or_create_collection("resume_embeddings")
    store = ChromaVectorStore(chroma_collection=collection)
    return store, collection


def has_embeddings(collection) -> bool:
    """
    Check whether the Chroma collection already contains stored embeddings.
    """
    try:
        count = collection.count()
        return (count or 0) > 0
    except Exception:
        return False


def reset_vector_store(path: str = "./chroma_db"):
    """
    Completely reset (delete + recreate) the Chroma collection.
    Used when the user requests a forced reindex.
    """
    client = chromadb.PersistentClient(path=path)

    try:
        client.delete_collection("resume_embeddings")
    except Exception:
        # Ignore errors if the collection does not exist
        pass

    # Re-create collection
    collection = client.get_or_create_collection("resume_embeddings")
    store = ChromaVectorStore(chroma_collection=collection)

    return store, collection