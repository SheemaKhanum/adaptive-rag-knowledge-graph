import os
import time
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd
from dotenv import load_dotenv
from pypdf import PdfReader

from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.run_config import RunConfig
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextRecall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

from router import route_query
from main import process_corpus, execute_adaptive_rag, execute_vector_baseline
from graph_module import extract_graph_context

load_dotenv()

# 1. Free Gemini + Local HuggingFace judges wrapped for ragas.evaluate()
judge_llm = LangchainLLMWrapper(
    ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.0,
    )
)
judge_embeddings = LangchainEmbeddingsWrapper(
    HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
)


def load_benchmark_corpus(pdf_paths: list) -> str:
    combined = ""
    for path in pdf_paths:
        if os.path.exists(path):
            reader = PdfReader(path)
            text = "\n".join([p.extract_text() or "" for p in reader.pages])
            combined += f"\n--- Start of {os.path.basename(path)} ---\n{text}\n"
    return combined


# 2. Stratified Evaluation Benchmark (1-Hop, Counting, and Multi-Hop)
TEST_CASES = [
    # --- 1. SINGLE-HOP FACTUAL QUERIES (Expected Route: VECTOR) ---
    {
        "category": "1-Hop Factual",
        "expected_route": "VECTOR",
        "question": "What causes systemic dyspnea in patients taking Ticagrelor?",
        "reference": "Ticagrelor causes systemic dyspnea (shortness of breath) by inhibiting adenosine reuptake in central and peripheral neurons.",
    },
    {
        "category": "1-Hop Factual",
        "expected_route": "VECTOR",
        "question": "What is the mechanism of action of Levetiracetam in maintenance anti-seizure therapy?",
        "reference": "Levetiracetam binds to the synaptic vesicle protein 2A (SV2A) to inhibit neurotransmitter exocytosis.",
    },
    {
        "category": "1-Hop Factual",
        "expected_route": "VECTOR",
        "question": "What blood lactate threshold defines Lactic Acidosis, and what are its clinical symptoms?",
        "reference": "Lactic Acidosis is characterized by blood lactate levels exceeding 5 mmol/L, with clinical symptoms including severe muscle weakness, deep rapid hyperventilation (Kussmaul breathing), abdominal pain, and acute altered mental status.",
    },

    # --- 2. CORPUS-WIDE ENUMERATION & COUNTING (Expected Route: FULL_TEXT) ---
    {
        "category": "Corpus Enumeration",
        "expected_route": "FULL_TEXT",
        "question": "List all medications mentioned across all three clinical protocol documents.",
        "reference": "The medications mentioned across the three documents are Aspirin, Ticagrelor, Clopidogrel, Lisinopril, Metformin, intravenous Lorazepam, and Levetiracetam.",
    },
    {
        "category": "Corpus Enumeration",
        "expected_route": "FULL_TEXT",
        "question": "How many total numbered sections exist across all three clinical guidelines combined, and what are their titles?",
        "reference": "There are 6 numbered sections across all three documents: Coronary Artery Disease & Stent Placement, Hypertension and Renal Monitoring, Type 2 Diabetes & Metformin Pharmacotherapy, Lactic Acidosis Clinical Presentation, Metabolic Encephalopathy & Seizure Risk, and Maintenance Anti-Seizure Therapy.",
    },
    {
        "category": "Corpus Enumeration",
        "expected_route": "FULL_TEXT",
        "question": "Which clinical protocols mention acute altered mental status, and in what context?",
        "reference": "Both the Endocrinology & Metabolic Disorders Clinical Protocol and the Neurology Emergency & Metabolic Encephalopathy Protocol mention acute altered mental status: as a clinical symptom of Lactic Acidosis, and as a condition resulting from Metformin-induced Lactic Acidosis that can progress to Metabolic Encephalopathy and acute seizures.",
    },

    # --- 3. CROSS-DOCUMENT MULTI-HOP CAUSAL CHAINS (Expected Route: GRAPH) ---
    {
        "category": "Multi-Hop Causal (3-File)",
        "expected_route": "GRAPH",
        "question": "How can an ACE inhibitor prescribed after cardiac stent placement lead to seizures in a diabetic patient?",
        "reference": "Diabetic patients undergoing cardiac stenting are co-prescribed the ACE inhibitor Lisinopril, which can cause acute kidney injury or renal impairment. Renal impairment reduces Metformin clearance, causing Metformin accumulation that triggers Lactic Acidosis, which progresses to Metabolic Encephalopathy and secondary acute seizures.",
    },
    {
        "category": "Multi-Hop Causal (3-File)",
        "expected_route": "GRAPH",
        "question": "Why is Levetiracetam preferred over other anti-seizure medications for a diabetic patient with post-stent seizures who is on Dual Antiplatelet Therapy?",
        "reference": "Patients undergoing cardiac stent placement receive Dual Antiplatelet Therapy including the P2Y12 inhibitor Ticagrelor. When such a patient develops seizures from Metformin-induced Lactic Acidosis and Metabolic Encephalopathy, Levetiracetam is preferred for maintenance therapy because it does not interact with P2Y12 inhibitors like Ticagrelor or cause cardiac arrhythmias.",
    },
    {
        "category": "Multi-Hop Causal (3-File)",
        "expected_route": "GRAPH",
        "question": "What renal monitoring is required when co-prescribing Lisinopril with Metformin after PCI, and what metabolic emergency occurs if renal clearance drops?",
        "reference": "Patients receiving Lisinopril alongside oral antidiabetic agents like Metformin after PCI must undergo weekly serum creatinine and blood urea nitrogen monitoring to prevent acute renal impairment; if renal impairment occurs, reduced Metformin clearance leads to Metformin accumulation and Lactic Acidosis.",
    },
]


def run_benchmark(pdf_files: list):
    corpus_text = load_benchmark_corpus(pdf_files)
    if not corpus_text.strip():
        raise FileNotFoundError("Update pdf_files paths to point to your 3 clinical PDFs.")

    retriever, graph = process_corpus(corpus_text)

    baseline_samples = []
    adaptive_samples = []
    telemetry_rows = []

    for tc in TEST_CASES:
        q = tc["question"]
        ref = tc["reference"]

        # --- Baseline Vector RAG ---
        t0 = time.time()
        b_docs = retriever.invoke(q)
        b_contexts = [d.page_content.strip() for d in b_docs]
        b_ans = execute_vector_baseline(q, retriever)
        b_time = round(time.time() - t0, 2)

        baseline_samples.append(
            SingleTurnSample(user_input=q, response=b_ans, retrieved_contexts=b_contexts, reference=ref)
        )

        # --- Proposed Adaptive RAG ---
        t1 = time.time()
        assigned_route = route_query(q)
        a_ans = execute_adaptive_rag(q, corpus_text, retriever, graph, route=assigned_route)
        a_time = round(time.time() - t1, 2)

        if assigned_route == "VECTOR":
            a_contexts = [d.page_content.strip() for d in retriever.invoke(q)]
        elif assigned_route == "FULL_TEXT":
            a_contexts = [corpus_text]
        else:
            a_contexts = [extract_graph_context(graph, query=q)] + [
                d.page_content.strip() for d in retriever.invoke(q)
            ]

        adaptive_samples.append(
            SingleTurnSample(user_input=q, response=a_ans, retrieved_contexts=a_contexts, reference=ref)
        )

        telemetry_rows.append(
            {
                "Category": tc["category"],
                "Expected_Route": tc["expected_route"],
                "Predicted_Route": assigned_route,
                "Route_Match": assigned_route == tc["expected_route"],
                "Baseline_Latency_s": b_time,
                "Adaptive_Latency_s": a_time,
            }
        )

    metrics = [
        Faithfulness(llm=judge_llm),
        AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings,strictness=1),
        ContextRecall(llm=judge_llm),
    ]
    safe_run_config = RunConfig(max_workers=2, timeout=120)

    print("Evaluating Baseline Vector RAG with RAGAS...")
    b_scores = evaluate(
        dataset=EvaluationDataset(samples=baseline_samples),
        metrics=metrics,
        run_config=safe_run_config,
    ).to_pandas()

    print("Evaluating Proposed Adaptive RAG with RAGAS...")
    a_scores = evaluate(
        dataset=EvaluationDataset(samples=adaptive_samples),
        metrics=metrics,
        run_config=safe_run_config,
    ).to_pandas()

    telemetry_df = pd.DataFrame(telemetry_rows)
    summary = pd.concat(
        [
            telemetry_df,
            b_scores[["faithfulness", "answer_relevancy", "context_recall"]].add_prefix("Baseline_"),
            a_scores[["faithfulness", "answer_relevancy", "context_recall"]].add_prefix("Adaptive_"),
        ],
        axis=1,
    )

    summary.to_csv("benchmark_results.csv", index=False)
    print("\n=== FINAL BENCHMARK SUMMARY ===")
    print(summary.to_string(index=False))
    print("\nSaved full results to benchmark_results.csv")


if __name__ == "__main__":
    # Point these to wherever your 3 sample PDFs are stored
    SAMPLE_PDFS = [
        r"C:\Users\Admin\Downloads\cardiology_patient.pdf",
        r"C:\Users\Admin\Downloads\endocrine_diabetes.pdf",
        r"C:\Users\Admin\Downloads\neurology_emergency.pdf",
    ]
    run_benchmark(SAMPLE_PDFS)