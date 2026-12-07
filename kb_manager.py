import os
import json
import networkx as nx
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

KB_DIR = "persistent_kb"

def save_knowledge_base(retriever, graph: nx.DiGraph, corpus_text: str, kb_name: str = "Clinical_Drug_Interaction_KB"):
    """Saves FAISS vectorstore, NetworkX DiGraph, and corpus text to disk."""
    target_dir = os.path.join(KB_DIR, kb_name)
    os.makedirs(target_dir, exist_ok=True)

    # 1. Save FAISS Vector Store from retriever
    retriever.vectorstore.save_local(os.path.join(target_dir, "faiss_index"))

    # 2. Save Canonical Knowledge Graph as readable JSON
    graph_data = {
        "kb_name": kb_name,
        "num_nodes": graph.number_of_nodes(),
        "num_edges": graph.number_of_edges(),
        "nodes": list(graph.nodes()),
        "triples": [
            {
                "subject": u,
                "predicate": data.get("relation", "related_to"),
                "object": v,
                "source": data.get("source", "clinical_protocol")
            }
            for u, v, data in graph.edges(data=True)
        ]
    }
    with open(os.path.join(target_dir, "knowledge_graph.json"), "w", encoding="utf-8") as f:
        json.dump(graph_data, f, indent=2, ensure_ascii=False)

    # 3. Save Corpus Text so FULL_TEXT route also works on loaded KB
    with open(os.path.join(target_dir, "corpus.txt"), "w", encoding="utf-8") as f:
        f.write(corpus_text)

    return target_dir


def load_knowledge_base(kb_name: str = "Clinical_Drug_Interaction_KB"):
    """Loads saved FAISS retriever, NetworkX DiGraph, and corpus text from disk."""
    target_dir = os.path.join(KB_DIR, kb_name)
    if not os.path.exists(target_dir):
        return None, None, None

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(
        os.path.join(target_dir, "faiss_index"),
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    with open(os.path.join(target_dir, "knowledge_graph.json"), "r", encoding="utf-8") as f:
        graph_data = json.load(f)

    graph = nx.DiGraph()
    for node in graph_data["nodes"]:
        graph.add_node(node)
    for t in graph_data["triples"]:
        graph.add_edge(t["subject"], t["object"], relation=t["predicate"], source=t["source"])

    with open(os.path.join(target_dir, "corpus.txt"), "r", encoding="utf-8") as f:
        corpus_text = f.read()

    return retriever, graph, corpus_text