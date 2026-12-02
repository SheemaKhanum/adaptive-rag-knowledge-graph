# Adaptive RAG with Dynamic Knowledge Graph Fusion

An M.Tech thesis implementation of a domain-agnostic **Adaptive Retrieval-Augmented Generation (RAG)** system that dynamically routes queries across three specialized retrieval paths based on query complexity:
1. **Dense Vector Search (`VECTOR`)** — Fast semantic lookup via FAISS for single-hop factual queries.
2. **Query-Anchored Knowledge Graph Traversal (`GRAPH`)** — Automated `(Subject, Predicate, Object)` triple extraction, embedding-based entity canonicalization (`all-MiniLM-L6-v2`), and $k$-hop subgraph pruning via NetworkX + interactive PyVis visualization for cross-document multi-hop reasoning.
3. **Full-Corpus Scan (`FULL_TEXT`)** — Complete context aggregation for global enumeration and counting queries.

## Architecture
- **Ingestion:** Dual indexing into FAISS (chunk embeddings) and NetworkX `DiGraph` (LLM OpenIE + cosine-similarity entity resolution).
- **Routing:** Two-tier hybrid router combining deterministic syntactic rules (`FULL_TEXT`) and LLM semantic classification (`VECTOR` vs. `GRAPH`).
- **Evaluation:** Benchmarked using **RAGAS v0.4+** (`Faithfulness`, `Answer Relevancy`, `Context Recall`), achieving **+24.4% overall macro-average Faithfulness** and **+69.2% Faithfulness / +200% Context Recall** on 3-document multi-hop causal chains over standard Vector RAG.

## Quickstart
```bash
# 1. Clone & set up virtual environment
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure API key
echo "GOOGLE_API_KEY=your_api_key_here" > .env

# 3. Launch the interactive Streamlit demo
streamlit run app.py

# 4. (Optional) Run the offline RAGAS benchmark
python evaluate.py