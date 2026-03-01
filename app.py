import bootstrap_env  # must be the very first import
import streamlit as st
from ingestion.pipeline import run_pipeline, extract_candidate_info, summarize_experience
from agent.agent import build_agent
from agent.tools import (
    retrieve_candidates_tool,
    general_knowledge_tool,
    list_top_candidates_tool,
)

st.set_page_config(
    page_title="Resume Screening App with LlamaIndex",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------
# Styles
# ---------------------------
st.markdown(
    """
    <style>
    .candidate-card {
        border: 1px solid #ddd;
        padding: 15px;
        margin: 10px 0;
        border-radius: 8px;
        background: #f9f9f9;
    }
    .resume-header {
        color: #1f77b4;
        font-size: 18px;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------
# Session flags
# ---------------------------
if "rebuild_counter" not in st.session_state:
    st.session_state["rebuild_counter"] = 0
if "agent_messages" not in st.session_state:
    st.session_state["agent_messages"] = []
if "agent_busy" not in st.session_state:
    st.session_state["agent_busy"] = False
if "tool_log" not in st.session_state:
    st.session_state["tool_log"] = []  # simple debug log


# ---------------------------
# Caching helpers
# ---------------------------
@st.cache_resource
def load_index(revision: int = 0):
    """Load or rebuild the vector index."""
    force = revision > 0
    if force:
        st.info("⏳ Rebuilding index (may take several minutes)…")
    return run_pipeline(force_reindex=force)


@st.cache_resource
def get_agent():
    tools = [
        retrieve_candidates_tool,
        general_knowledge_tool,
        list_top_candidates_tool,
    ]
    return build_agent(tools)


@st.cache_data(show_spinner=False)
def cached_extract_info(doc_id: str | None, full_text: str) -> str:
    """Cache candidate info by a stable key."""
    key = doc_id or f"hash_{hash(full_text)}"
    # The cache key is derived from function + args automatically by Streamlit.
    return extract_candidate_info(full_text)


@st.cache_data(show_spinner=False)
def cached_summarize(doc_id: str | None, full_text: str) -> str:
    key = doc_id or f"hash_{hash(full_text)}"
    return summarize_experience(full_text)


# ---------------------------
# Sidebar
# ---------------------------
with st.sidebar:
    st.header("⚙️ Controls")
    if st.button("🔄 Rebuild index (full reindex)"):
        st.session_state["rebuild_counter"] += 1
        st.rerun()


# ---------------------------
# Main load
# ---------------------------
index, documents = load_index(st.session_state["rebuild_counter"])
engine = index.as_query_engine()
agent = get_agent()

st.title("📄 Resume Screening App powered by LlamaIndex")
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["🔍 Search Resumes", "👥 Browse Candidates", "🤖 Agent Chat"])

# ============================================================
# TAB 1 — Search
# ============================================================
with tab1:
    st.subheader("Search in resume embeddings")
    query = st.text_input(
        "Enter search query:",
        placeholder="e.g. Senior Python developer with ML experience",
    )

    if query:
        try:
            response = engine.query(query)

            st.markdown("### Answer")
            try:
                st.write(response.response)
            except Exception:
                st.write(str(response))

            # Sources
            try:
                nodes = response.source_nodes or []
            except Exception:
                nodes = []

            if nodes:
                with st.expander(f"📚 Retrieved chunks ({len(nodes)})"):
                    for i, node in enumerate(nodes, 1):
                        try:
                            score = node.score
                        except Exception:
                            score = None
                        score_str = f"{score:.4f}" if isinstance(score, float) else "N/A"

                        meta = node.metadata or {}
                        source_name = (
                            meta.get("file_name")
                            or meta.get("source")
                            or meta.get("document_id")
                            or "Unknown"
                        )
                        text_fragment = node.text or ""

                        st.markdown(
                            f"**Source {i}** — Score `{score_str}` — File: `{source_name}`"
                        )
                        st.markdown(
                            "> "
                            + (
                                text_fragment[:500] + "..."
                                if len(text_fragment) > 500
                                else text_fragment
                            )
                        )
                        st.divider()

        except Exception as e:
            st.exception(e)

# ============================================================
# TAB 2 — Browse (lazy per-candidate compute)
# ============================================================
with tab2:
    st.subheader("Browse all candidates")

    if not documents:
        st.warning("No resumes found in data/resumes/")
    else:
        total_docs = len(documents)
        st.info(f"Total resumes loaded: {total_docs}")

        # Keep UI responsive: don't render too many heavy cards at once
        upper = min(30, total_docs)
        min_value = 1
        default_val = min(10, upper)
        max_show = st.slider(
            "How many candidates to display",
            min_value=min_value,
            max_value=upper,
            value=default_val,
            step=1,
        )

        for idx, doc in enumerate(documents[:max_show], 1):
            text = doc.text or ""
            meta = doc.metadata or {}
            doc_id = getattr(doc, "doc_id", None)

            candidate_id = (
                meta.get("file_name")
                or meta.get("file_path")
                or meta.get("source")
                or meta.get("document_id")
                or f"Candidate_{idx}"
            )

            with st.expander(f"👤 Candidate #{idx} — {candidate_id}", expanded=False):
                col1, col2 = st.columns(2)

                # Candidate Info (on-demand)
                with col1:
                    st.markdown("### 🧑 Candidate Information")
                    if st.button(f"Extract info ▸", key=f"btn_info_{idx}"):
                        with st.spinner("Extracting info…"):
                            try:
                                info = cached_extract_info(doc_id, text)
                                st.info(info)
                            except Exception as e:
                                st.exception(e)
                    else:
                        st.caption("Click **Extract info** to analyze basic profile fields.")

                # Summary (on-demand)
                with col2:
                    st.markdown("### ⭐ Professional Summary")
                    if st.button(f"Generate summary ▸", key=f"btn_sum_{idx}"):
                        with st.spinner("Summarizing…"):
                            try:
                                summary = cached_summarize(doc_id, text)
                                st.success(summary)
                            except Exception as e:
                                st.exception(e)
                    else:
                        st.caption("Click **Generate summary** to create a 3–4 sentence summary.")

                # Preview (lightweight)
                st.markdown("### 📝 Resume Preview")
                preview_text = text[:1000] + "..." if len(text) > 1000 else text
                st.text_area("Content:", value=preview_text, height=180, disabled=True)

        if total_docs > max_show:
            st.caption(
                f"Showing first {max_show} candidates (out of {total_docs}). Increase the slider to load more."
            )

# ============================================================
# TAB 3 — Agent Chat (form + direct tool buttons + simple log)
# ============================================================
with tab3:
    st.subheader("Chat with ReAct Agent")

    # Render history
    for role, content in st.session_state["agent_messages"]:
        if role == "user":
            st.markdown(f"**You:** {content}")
        else:
            st.markdown(f"**Agent:** {content}")

    # Chat form (prevents re-run on each keystroke)
    with st.form("agent_form", clear_on_submit=False):
        user_input = st.text_input(
            "Enter your message for the agent:",
            placeholder="e.g. Find candidates with 5+ years of Python and Flask",
            disabled=st.session_state["agent_busy"],
        )

        colA, colB, colC = st.columns(3)
        with colA:
            prefer_retrieval = st.checkbox(
                "Prefer retrieval", value=True, disabled=st.session_state["agent_busy"]
            )
        with colB:
            top_k = st.slider(
                "Top-K", min_value=3, max_value=20, value=7, step=1,
                disabled=st.session_state["agent_busy"]
            )
        with colC:
            mmr_mode = st.selectbox(
                "Shortlist mode", options=["default", "mmr"], index=1,
                disabled=st.session_state["agent_busy"]
            )

        submitted = st.form_submit_button("Send", disabled=st.session_state["agent_busy"])

    # Agent flow
    if submitted and user_input and not st.session_state["agent_busy"]:
        st.session_state["agent_busy"] = True
        steer_hint = ""
        if prefer_retrieval:
            steer_hint += " If relevant, consider using the retrieve_candidates tool."
        steer_hint += f" Shortlist hint: list_top_candidates (mode={mmr_mode}, k={top_k})."
        prompt = f"{user_input}\n\n(top_k={top_k}).{steer_hint}"

        with st.spinner("Agent is thinking…"):
            try:
                resp = agent.chat(prompt)
                answer = getattr(resp, "response", None) or str(resp)
                st.session_state["agent_messages"].append(("user", user_input))
                st.session_state["agent_messages"].append(("agent", answer))
                st.session_state["tool_log"].append("Agent: decided response")

                # Render last turn immediately (no st.rerun)
                st.markdown(f"**You:** {user_input}")
                st.markdown(f"**Agent:** {answer}")

            except Exception as e:
                st.exception(e)
            finally:
                st.session_state["agent_busy"] = False

    # ---- Direct tool buttons (bypass the agent) ----
    st.markdown("#### Run a tool directly (bypass the agent)")
    direct_col1, direct_col2 = st.columns(2)

    with direct_col1:
        if st.button("▶️ Run Retrieval (show sources)", disabled=st.session_state["agent_busy"]):
            q = user_input or "Python developer"
            with st.spinner("Retrieving…"):
                try:
                    from agent.tools import retrieve_candidates
                    md = retrieve_candidates(q, k=top_k)
                    st.session_state["agent_messages"].append(("user", f"[Direct Retrieval] {q}"))
                    st.session_state["agent_messages"].append(("agent", md))
                    st.session_state["tool_log"].append(f"Direct: retrieve_candidates(q='{q}', k={top_k})")
                    st.markdown(f"**You:** [Direct Retrieval] {q}")
                    st.markdown(f"**Agent:** {md}")
                except Exception as e:
                    st.exception(e)

    with direct_col2:
        if st.button("▶️ Run Shortlist", disabled=st.session_state["agent_busy"]):
            q = user_input or "Python developer"
            with st.spinner("Shortlisting…"):
                try:
                    from agent.tools import list_top_candidates
                    text = list_top_candidates(q, k=top_k, mode=mmr_mode)
                    st.session_state["agent_messages"].append(("user", f"[Direct Shortlist] {q}"))
                    st.session_state["agent_messages"].append(("agent", text))
                    st.session_state["tool_log"].append(
                        f"Direct: list_top_candidates(q='{q}', k={top_k}, mode='{mmr_mode}')"
                    )
                    st.markdown(f"**You:** [Direct Shortlist] {q}")
                    st.markdown(f"**Agent:** {text}")
                except Exception as e:
                    st.exception(e)

    # ---- Simple log ----
    with st.expander("🧪 Tool Log (debug)"):
        if st.session_state["tool_log"]:
            for line in st.session_state["tool_log"][-20:]:
                st.code(line)
        else:
            st.caption("No tool calls recorded yet.")

st.markdown("---")
st.caption("Powered by LlamaIndex • OpenAI Embeddings • ChromaDB")