"""
Toolbox for the ReAct agent.

Included tools:
- retrieve_candidates(query: str, k: int = 5) -> str
- general_knowledge(question: str, style: str = "concise") -> str
- list_top_candidates(query: str, k: int = 5, mode: str = "default") -> str

Notes:
- All tools are exported as LlamaIndex FunctionTool for easy agent wiring.
- Retrieval tools reuse the same Chroma-backed VectorStoreIndex.
"""
from __future__ import annotations
import bootstrap_env

from typing import List, Any, Tuple
from collections import OrderedDict

from dotenv import load_dotenv
from llama_index.llms.openai import OpenAI
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.tools import FunctionTool

from ingestion.vector_store import create_vector_store, has_embeddings
from ingestion.pipeline import run_pipeline


# Initialize environment and LLM
load_dotenv()
_llm = OpenAI(model="gpt-4o-mini")


def _build_or_attach_index() -> Tuple[VectorStoreIndex, Any]:
    """
    Return a VectorStoreIndex attached to the Chroma collection.
    If the collection is empty, trigger the ingestion pipeline (no force reindex),
    then re-attach.
    """
    store, collection = create_vector_store()

    if has_embeddings(collection):
        storage_context = StorageContext.from_defaults(vector_store=store)
        index = VectorStoreIndex.from_vector_store(
            vector_store=store,
            storage_context=storage_context,
        )
        return index, collection

    # Collection is empty — attempt to build embeddings via the pipeline.
    try:
        index, _documents = run_pipeline(force_reindex=False)
        # Refresh collection handle after pipeline
        _, collection = create_vector_store()
        return index, collection
    except Exception as e:
        raise RuntimeError(
            f"Chroma store is empty and ingestion pipeline failed: {e}"
        )


def _summarize_hits(query: str, hits: List[Any]) -> str:
    """
    Build a concise answer from the retrieved top chunks using the LLM.
    """
    if not hits:
        return "No relevant resume content found for your query."

    MAX_SNIPPETS = 8
    MAX_CHARS = 650

    lines = []
    for i, n in enumerate(hits[:MAX_SNIPPETS], start=1):
        # Try to robustly extract text and metadata from NodeWithScore
        try:
            text = (n.node.get_content() or n.node.text or "").strip()
        except Exception:
            text = (getattr(n, "text", "") or "").strip()
        text = text[:MAX_CHARS]

        meta = getattr(n, "metadata", None) or getattr(n.node, "metadata", {}) or {}
        source_name = (
            meta.get("file_name")
            or meta.get("source")
            or meta.get("file_path")
            or meta.get("document_id")
            or f"source_{i}"
        )
        score = getattr(n, "score", None)
        score_str = f"{score:.4f}" if isinstance(score, float) else "N/A"

        lines.append(f"[{i}] (score={score_str}) file={source_name}\n{text}")

    context = "\n\n".join(lines)

    prompt = f"""
You are a recruiting assistant. Based only on the resume snippets below, answer the user's query.
Be concise and specific. Highlight skills, tech stack, and experience. Do not make up facts.

User query:
{query}

Top matching snippets:
{context}

Produce:
1) A brief answer (3–6 sentences) summarizing how the retrieved candidates match the query.
2) 3–5 bullet points with key skills or facts supporting your answer.
""".strip()

    resp = _llm.complete(prompt)
    return (resp.text or "").strip()


def _format_sources(hits: List[Any]) -> str:
    """
    Return a compact list of unique source files for transparency.
    """
    if not hits:
        return ""

    seen = OrderedDict()
    for n in hits:
        meta = getattr(n, "metadata", None) or getattr(n.node, "metadata", {}) or {}
        source_name = (
            meta.get("file_name")
            or meta.get("source")
            or meta.get("file_path")
            or meta.get("document_id")
            or "Unknown"
        )
        seen[source_name] = True

    if not seen:
        return ""

    src_list = "\n".join(f"- {name}" for name in list(seen.keys())[:10])
    return f"\nSources (files):\n{src_list}"


def retrieve_candidates(query: str, k: int = 5) -> str:
    """
    Perform semantic retrieval over the ChromaDB-backed resume index and
    return a concise, human-readable answer with sources.

    Args:
        query: Natural language query (e.g., "Senior Python developer with ML experience").
        k: Top-k results to retrieve (default: 5).

    Returns:
        Markdown string containing the answer and sources list.
    """
    if not isinstance(query, str) or not query.strip():
        return "Please provide a non-empty text query."

    index, _collection = _build_or_attach_index()
    retriever = index.as_retriever(similarity_top_k=max(1, int(k)))

    try:
        hits = retriever.retrieve(query)
    except Exception as e:
        return f"Retriever error: {e}"

    summary = _summarize_hits(query, hits)
    sources = _format_sources(hits)

    return f"{summary}\n{sources}"


retrieve_candidates_tool = FunctionTool.from_defaults(
    fn=retrieve_candidates,
    name="retrieve_candidates",
    description=(
        "Retrieve relevant candidate information from the ChromaDB-backed resume index "
        "using semantic search. Returns a concise summary and sources."
    ),
)


# ---------------------------
# Additional Tool 1: General Knowledge
# ---------------------------

def general_knowledge(question: str, style: str = "concise") -> str:
    """
    Answer general questions unrelated to resumes. Useful for broader conversations.
    Args:
        question: Natural language question.
        style: "concise" | "detailed" — controls response verbosity.
    """
    if not isinstance(question, str) or not question.strip():
        return "Please provide a non-empty question."

    if style not in {"concise", "detailed"}:
        style = "concise"

    prompt = f"""
You are a helpful, accurate assistant. Answer the user's question clearly.
Style: {style}

Question:
{question}
""".strip()

    resp = _llm.complete(prompt)
    return (resp.text or "").strip()


general_knowledge_tool = FunctionTool.from_defaults(
    fn=general_knowledge,
    name="general_knowledge",
    description="Answer general-purpose questions unrelated to resumes.",
)


# ---------------------------
# Additional Tool 2: Top Candidates Shortlist
# ---------------------------

def list_top_candidates(query: str, k: int = 5, mode: str = "default") -> str:
    """
    Produce a shortlist of top candidate files with a one-line rationale per item.
    Args:
        query: Natural language query for candidate search.
        k: number of top results to retrieve (default 5).
        mode: retrieval mode: "default" or "mmr" (diversity-focused).
    """
    if not isinstance(query, str) or not query.strip():
        return "Please provide a non-empty query."

    index, _collection = _build_or_attach_index()

    # Optional diversity (MMR) mode if supported
    retriever = index.as_retriever(
        similarity_top_k=max(1, int(k)),
        vector_store_query_mode="mmr" if mode == "mmr" else "default",
    )

    try:
        hits = retriever.retrieve(query)
    except Exception as e:
        return f"Retriever error: {e}"

    if not hits:
        return "No candidates found."

    # Build brief shortlist: filename + one-line reason
    lines = []
    for i, n in enumerate(hits, start=1):
        try:
            text = (n.node.get_content() or n.node.text or "").strip()
        except Exception:
            text = (getattr(n, "text", "") or "").strip()
        meta = getattr(n, "metadata", None) or getattr(n.node, "metadata", {}) or {}
        source_name = (
            meta.get("file_name")
            or meta.get("source")
            or meta.get("file_path")
            or meta.get("document_id")
            or f"candidate_{i}"
        )

        # Ask LLM for a one-liner justification focused on the query
        one_liner_prompt = f"""
User query: {query}
Resume snippet:
{text[:600]}

Write ONE short line (<=25 words) explaining why this candidate might fit the query.
Avoid generic language; be specific about skills/experience if present.
""".strip()
        reason = (_llm.complete(one_liner_prompt).text or "").strip()
        reason = " ".join(reason.split())
        if len(reason) > 180:
            reason = reason[:177] + "..."

        score = getattr(n, "score", None)
        score_str = f"{score:.4f}" if isinstance(score, float) else "N/A"
        lines.append(f"{i}. {source_name} (score={score_str}) — {reason}")

    return "\n".join(lines)


list_top_candidates_tool = FunctionTool.from_defaults(
    fn=list_top_candidates,
    name="list_top_candidates",
    description=(
        "Return a shortlist of top candidate files matching a query, with a one-line rationale per item. "
        "Supports retrieval mode 'default' or 'mmr' (diversity)."
    ),
)


__all__ = [
    "retrieve_candidates",
    "retrieve_candidates_tool",
    "general_knowledge",
    "general_knowledge_tool",
    "list_top_candidates",
    "list_top_candidates_tool",
]