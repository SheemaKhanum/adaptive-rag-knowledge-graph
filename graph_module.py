import os
import re
import ast
import json
import numpy as np
import networkx as nx
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

extractor_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.0,
)

# Local embedding model (already cached on your machine, zero API cost)
_entity_embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

TRIPLET_PROMPT = PromptTemplate.from_template(
    """You are a general-purpose Knowledge Graph extraction engine.
Extract key factual relationships from the provided text as a JSON list of [Subject, Predicate, Object] triplets.

Rules:
1. Domain-Agnostic: Extract entities and relationships across ANY domain (technical, legal, financial, scientific, medical, organizational, etc.).
2. Canonical Naming: Keep entity names concise, standardized, and consistent across sentences so shared entities connect into a unified graph.
3. Concise Predicates: Use clear, active verb phrases for predicates (e.g., "causes", "depends on", "regulates", "acquired", "triggers", "requires").
4. Output Format: Return ONLY a valid JSON array of 3-element arrays. No markdown fences, no commentary.

Example Output:
[["Entity A", "triggers", "Event B"], ["Event B", "violates", "Policy C"]]

Text:
{text}
"""
)


def extract_triplets(corpus_text: str) -> list:
    """Extracts domain-agnostic [Subject, Predicate, Object] triplets from any text."""
    if not corpus_text or not corpus_text.strip():
        return []

    chunk_size = 4000
    chunks = [corpus_text[i : i + chunk_size] for i in range(0, len(corpus_text), chunk_size)]
    all_triplets = []

    chain = TRIPLET_PROMPT | extractor_llm

    for chunk in chunks:
        try:
            response = chain.invoke({"text": chunk})
            if isinstance(response.content, list):
                raw_output = str(response.content[0].get("text", "")).strip()
            else:
                raw_output = str(response.content).strip()

            # Extract the JSON array even if the LLM included surrounding text or markdown
            match = re.search(r"\[.*\]", raw_output, re.DOTALL)
            json_str = match.group(0) if match else raw_output

            try:
                triplets = json.loads(json_str)
            except json.JSONDecodeError:
                triplets = ast.literal_eval(json_str)

            for item in triplets:
                if isinstance(item, (list, tuple)) and len(item) == 3:
                    subj = str(item[0]).strip()
                    pred = str(item[1]).strip()
                    obj = str(item[2]).strip()
                    if subj and pred and obj:
                        all_triplets.append((subj, pred, obj))
        except Exception as e:
            print(f"Triplet extraction warning on chunk: {e}")

    return all_triplets


def _resolve_entity_names(triplets: list, similarity_threshold: float = 0.86) -> list:
    """Merges synonymous entity strings using cosine similarity over local embeddings."""
    if not triplets:
        return []

    unique_entities = list({e for s, _, o in triplets for e in (s, o)})
    if len(unique_entities) <= 1:
        return triplets

    vectors = np.array(_entity_embedder.embed_documents(unique_entities))
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norm_vectors = vectors / np.clip(norms, 1e-10, None)

    canonical_map = {}
    kept_indices = []

    for idx, entity in enumerate(unique_entities):
        matched = False
        for k_idx in kept_indices:
            sim = float(np.dot(norm_vectors[idx], norm_vectors[k_idx]))
            if sim >= similarity_threshold:
                canonical_map[entity] = unique_entities[k_idx]
                matched = True
                break
        if not matched:
            canonical_map[entity] = entity
            kept_indices.append(idx)

    resolved = []
    for s, p, o in triplets:
        cs, co = canonical_map[s], canonical_map[o]
        if cs != co:
            resolved.append((cs, p, co))
    return resolved


def build_knowledge_graph(triplets: list, resolve_entities: bool = True) -> nx.DiGraph:
    """Constructs a directed NetworkX graph with safe embedding-based entity resolution."""
    if resolve_entities:
        try:
            triplets = _resolve_entity_names(triplets)
        except Exception as e:
            print(f"Entity resolution fallback (using raw triplets): {e}")

    graph = nx.DiGraph()
    for subj, pred, obj in triplets:
        graph.add_edge(subj, obj, label=pred, title=pred)
    return graph


def extract_graph_context(graph: nx.DiGraph, query: str = None, max_hops: int = 3, top_k_seeds: int = 3) -> str:
    """Serializes directed edges in the NetworkX graph, pruning to a k-hop subgraph on large graphs."""
    if graph.number_of_edges() == 0:
        return "No relational triplets extracted."

    target_graph = graph

    if query and graph.number_of_edges() > 25:
        nodes = list(graph.nodes())
        node_vecs = np.array(_entity_embedder.embed_documents(nodes))
        q_vec = np.array(_entity_embedder.embed_query(query))

        node_norms = np.linalg.norm(node_vecs, axis=1)
        q_norm = np.linalg.norm(q_vec)
        sims = (node_vecs @ q_vec) / np.clip(node_norms * q_norm, 1e-10, None)

        seed_indices = np.argsort(sims)[::-1][:top_k_seeds]
        undirected = graph.to_undirected()
        sub_nodes = set()
        for idx in seed_indices:
            ego = nx.ego_graph(undirected, nodes[idx], radius=max_hops)
            sub_nodes.update(ego.nodes())

        pruned = graph.subgraph(sub_nodes)
        if pruned.number_of_edges() > 0:
            target_graph = pruned

    chains = [
        f"{u} --[{data.get('label', 'related_to')}]--> {v}"
        for u, v, data in target_graph.edges(data=True)
    ]
    return "\n".join(chains)