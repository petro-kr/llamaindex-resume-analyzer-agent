from ingestion.load_resumes import load_resumes
from ingestion.split_chunks import get_chunker
from ingestion.generate_embeddings import get_embedding_model
from ingestion.vector_store import create_vector_store, has_embeddings, reset_vector_store

from dotenv import load_dotenv
from llama_index.llms.openai import OpenAI
from llama_index.core import VectorStoreIndex, Settings, StorageContext, Document
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.node_parser import SentenceSplitter

from llama_index.core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import json
from pathlib import Path
from collections import Counter
from typing import List, Optional


load_dotenv()

# -----------------------------
# Global LlamaIndex settings
# -----------------------------
llm = OpenAI(model="gpt-4o-mini")
Settings.embed_model = get_embedding_model()
Settings.chunk_size = 512
Settings.chunk_overlap = 50


# -----------------------------
# Cache for original documents
# -----------------------------
_CACHE_DIR = Path("./cache")
_DOCS_CACHE = _CACHE_DIR / "docs.jsonl"


def _ensure_cache_dir() -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _save_docs_cache(documents: List[Document]) -> None:
    """Save a minimal snapshot of documents to disk (text + metadata + doc_id)."""
    _ensure_cache_dir()
    with _DOCS_CACHE.open("w", encoding="utf-8") as f:
        for doc in documents:
            try:
                payload = {
                    "doc_id": doc.doc_id,
                    "text": doc.text or "",
                    "metadata": doc.metadata or {},
                }
            except Exception:
                # Fallback if Document implementation differs
                payload = {
                    "doc_id": None,
                    "text": "",
                    "metadata": {},
                }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _load_docs_cache() -> Optional[List[Document]]:
    """Rebuild cached documents into LlamaIndex Document objects."""
    if not _DOCS_CACHE.exists():
        return None

    docs: List[Document] = []
    with _DOCS_CACHE.open("r", encoding="utf-8") as f:
        for line in f:
            payload = json.loads(line)
            doc = Document(
                text=payload.get("text", ""),
                metadata=payload.get("metadata", {}),
                doc_id=payload.get("doc_id"),
            )
            docs.append(doc)
    return docs


def _split_text_full(text: str, chunk_size: int = 2000, overlap: int = 200) -> List[str]:
    """Split a full resume text into chunks suitable for map-reduce prompts."""
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_text(text or "")


# ============================================================
#   Pydantic models for structured extraction
# ============================================================

class CandidateInfo(BaseModel):
    name: str
    title: str
    years_experience: Optional[float] = None


candidate_info_parser = PydanticOutputParser(CandidateInfo)


def extract_candidate_info(text: str) -> str:
    """
    Extract name, professional title, and years of experience across the FULL resume
    using map-reduce + PydanticOutputParser for strict structured output.

    Note: In LlamaIndex 0.14.x, `PydanticOutputParser.format()` takes a single string;
    it already includes schema instructions internally, so we do not inject schema ourselves.
    """
    chunks = _split_text_full(text)
    partials: List[CandidateInfo] = []

    for i, chunk in enumerate(chunks, 1):
        prompt = candidate_info_parser.format(
            f"""
Extract the following candidate information from the resume fragment.

Required fields:
- name (full name if possible; use "Not found" if missing)
- title (general professional role, e.g., "Software Engineer" or "Data Scientist")
- years_experience (float number of years; estimate if ambiguous, or null if unknown)

Fragment #{i}:
{chunk}
""".strip()
        )

        resp = llm.complete(prompt)
        try:
            parsed: CandidateInfo = candidate_info_parser.parse(resp.text)
            partials.append(parsed)
        except Exception:
            # Skip malformed chunks
            continue

    if not partials:
        return (
            "Full name: Not found\n"
            "Profession/Title: Not found\n"
            "Years of experience: Not found"
        )

    names = [p.name for p in partials if p.name and p.name.lower() != "not found"]
    titles = [p.title for p in partials if p.title]
    years = [p.years_experience for p in partials if p.years_experience is not None]

    final_name = Counter(names).most_common(1)[0][0] if names else "Not found"
    final_title = Counter(titles).most_common(1)[0][0] if titles else "Not found"
    final_years = max(years) if years else "Not found"

    return (
        f"Full name: {final_name}\n"
        f"Profession/Title: {final_title}\n"
        f"Years of experience: {final_years}"
    )


def summarize_experience(text: str) -> str:
    """
    Create a 3–4 sentence professional summary over the FULL resume using map-reduce.
    """
    chunks = _split_text_full(text)
    mini_summaries: List[str] = []

    for i, chunk in enumerate(chunks, 1):
        prompt = f"""
Write a 1–2 sentence micro-summary of the candidate's experience based on the fragment below.
Be factual and avoid redundancies. Focus on skills, achievements, and core expertise.

Fragment #{i}:
{chunk}
        """.strip()

        resp = llm.complete(prompt)
        micro = (resp.text or "").strip()
        if micro:
            mini_summaries.append(micro)

    if not mini_summaries:
        return "No summary available."

    bullets = "\n".join(f"- {m}" for m in mini_summaries[:30])

    reduce_prompt = f"""
You are given factual bullets extracted from the candidate's resume.
Write a final 3–4 sentence professional summary highlighting:
- key strengths,
- core expertise,
- and main achievements.
Use only the information provided, avoid repetition and generic filler.

Bullets:
{bullets}
    """.strip()

    final = llm.complete(reduce_prompt)
    return (final.text or "").strip()


# ============================================================
#   Main ingestion pipeline with caching
# ============================================================

def run_pipeline(force_reindex: bool = False):
    """
    Build or reuse the vector index.

    Logic:
    - If embeddings exist AND documents cache exists AND force_reindex=False → reuse.
    - Otherwise, rebuild embeddings and cache.
    """
    print("[1/6] Attaching vector store…")
    vector_store, collection = create_vector_store()

    # Reuse existing store if possible
    if (not force_reindex) and has_embeddings(collection) and _DOCS_CACHE.exists():
        print("[✓] Reusing existing embeddings and cached documents.")
        documents = _load_docs_cache() or []

        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            storage_context=storage_context,
        )
        return index, documents

    # Forced rebuild
    if force_reindex:
        print("[!] Force reindex: resetting vector store…")
        vector_store, collection = reset_vector_store()

    # Load resumes
    print("[2/6] Loading resumes…")
    documents = load_resumes()
    print(f"      Loaded {len(documents)} documents")

    # Chunk + Embed
    print("[3/6] Creating ingestion pipeline…")
    docstore = SimpleDocumentStore()

    pipeline = IngestionPipeline(
        transformations=[
            get_chunker(),         # sentence-based splitting
            Settings.embed_model,  # embeddings
        ],
        vector_store=vector_store,
        docstore=docstore,
    )

    print("[4/6] Running ingestion pipeline…")
    nodes = pipeline.run(documents=documents, show_progress=True)

    # Save cache
    print("[5/6] Saving documents cache…")
    _save_docs_cache(documents)

    # Build index
    print("[6/6] Building index…")
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        docstore=docstore,
    )
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
    )

    try:
        print(f"      Total nodes: {len(nodes)}")
        print(f"      Total embeddings: {collection.count()}")
    except Exception:
        pass

    return index, documents