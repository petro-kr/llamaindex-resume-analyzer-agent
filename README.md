# 🤖 LlamaIndex Resume Analyzer — Agent Edition

This is the **Agent** edition of the resume screening app. It extends the base v2 with a **ReAct Agent** built on **LlamaIndex**, keeping **OpenAI embeddings** and **ChromaDB** for retrieval.
The application parses multiple resumes, splits them into semantic chunks, generates vector embeddings, stores them efficiently, and provides a web interface for searching and exploring candidate information.

This project is designed as an educational assessment for understanding LlamaIndex fundamentals and applying them in a real-world scenario.

---

# 🤖 LlamaIndex Resume Analyzer — Agent Edition

This Agent Edition extends the base app with a ReAct Agent built on LlamaIndex, while retaining OpenAI embeddings and a ChromaDB vector store for retrieval.

## ✨ Features
- ReAct Agent using OpenAI `gpt-4o-mini`
- Tools:
  - `retrieve_candidates`: semantic search + concise summary with sources
  - `list_top_candidates`: shortlist with one-line rationale per candidate (supports `mode="mmr"`)
  - `general_knowledge`: general Q&A unrelated to resumes
- Streamlit UI tab: **🤖 Agent Chat**

## 🚀 Quickstart
```bash
uv sync
# create .env with OPENAI_API_KEY=...
uv run streamlit run app.py

---

## 🛠️ Requirements

- Python **3.11+**
- `uv` package manager (recommended for fast dependency management)
- OpenAI API key
- Resume files inside `data/resumes/`

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-name/llamaindex-resume-analyzer-agent.git
cd llamaindex-resume-analyzer-agent


### 2. Initialize the environment using uv
uv sync

### 3. Create ENV
 - create .env file with OPENAI_API_KEY=...

### 4. Launch the Streamlit interface:
```bash
uv run streamlit run app.py 

### 5. Default address:
http://localhost:8501

---
