#!/usr/bin/env python3
"""
EXPERIMENTO RAG CBMDF - S1
Busca Lexical (BM25)
"""
import os

# Set environment variables before importing libraries to prevent multiprocessing conflicts
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from pathlib import Path
import pandas as pd
import numpy as np
import psutil
import gc
import time
import json
import re
from tqdm.auto import tqdm
from rank_bm25 import BM25Okapi

# Configuração de diretórios
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from modules.config import BASE_DIR, PROCESSED_DIR, GOLDSET_DIR
RESULTS_DIR = BASE_DIR / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 10

print(f"BASE_DIR: {BASE_DIR}")
print(f"PROCESSED_DIR: {PROCESSED_DIR}")
print(f"GOLDSET_DIR: {GOLDSET_DIR}")
print(f"RESULTS_DIR: {RESULTS_DIR}")


def tokenize(text: str):
    """Tokeniza texto em palavras."""
    if not isinstance(text, str):
        return []
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def normalize(text: str) -> str:
    """Normaliza texto."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def retrieve_bm25(query: str, bm25_index, top_k: int = TOP_K):
    """Função de recuperação BM25."""
    tokens = tokenize(query)
    scores = bm25_index.get_scores(tokens)
    ranked_idx = scores.argsort()[::-1][:top_k]
    ranked_scores = scores[ranked_idx]
    return list(zip(ranked_scores, ranked_idx))


def main():
    # Carregar dados
    print("\n[S1] Carregando dados...")
    chunks_df = pd.read_parquet(PROCESSED_DIR / "chunks_fixed.parquet")
    gold_path = GOLDSET_DIR / "goldset.json"
    with open(gold_path, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
    gold_df = pd.DataFrame(gold_data)

    print(f"N chunks: {len(chunks_df)}")
    print(f"Questões no goldset: {len(gold_df)}")

    # Setup BM25
    print("\n[S1] Preparando índice BM25...")
    corpus_texts = chunks_df["texto"].tolist()
    tokenized_corpus = [tokenize(t) for t in corpus_texts]

    process = psutil.Process(os.getpid())
    gc.collect()
    mem_before_s1 = process.memory_info().rss / (1024**2)
    print(f"[S1] Memória antes do índice BM25: {mem_before_s1:.2f} MB")

    bm25 = BM25Okapi(tokenized_corpus)
    print(f"[S1] Índice BM25 preparado com {len(corpus_texts)} chunks.")

    gc.collect()
    mem_after_s1 = process.memory_info().rss / (1024**2)
    mem_index_s1_mb = mem_after_s1 - mem_before_s1
    print(f"[S1] Memória depois do índice BM25: {mem_after_s1:.2f} MB")
    print(f"[S1] Memória usada pelo índice BM25 (~): {mem_index_s1_mb:.2f} MB")

    # Medir latência
    print("\n[S1] Medindo latência...")
    questions = gold_df["question"].tolist()

    # Warmup
    for q in questions[:5]:
        _ = retrieve_bm25(q, bm25, top_k=TOP_K)

    lat_per_call_s1 = []
    t0 = time.perf_counter()
    for q in questions:
        t_q0 = time.perf_counter()
        _ = retrieve_bm25(q, bm25, top_k=TOP_K)
        t_q1 = time.perf_counter()
        lat_per_call_s1.append(t_q1 - t_q0)
    t1 = time.perf_counter()

    latency_mean_s1 = float(np.mean(lat_per_call_s1))
    throughput_s1 = len(questions) / (t1 - t0)

    print(f"[S1] Latência média (s): {latency_mean_s1:.4f}")
    print(f"[S1] Throughput (qps): {throughput_s1:.3f}")

    # Montar df_ragas_s1 e salvar
    print("\n[S1] Processando questões e gerando resultados...")
    rows_s1 = []
    for _, r in tqdm(
        gold_df.iterrows(), total=len(gold_df), desc="S1 - Montando df_ragas_s1"
    ):
        q = r["question"]
        gt = r["ground_truth"]
        # Extrair reference_contexts do metadata para cálculo de context_precision e context_recall
        metadata = r.get("metadata", {})
        if isinstance(metadata, dict):
            ref_ctx = metadata.get("context", "")
        else:
            ref_ctx = ""
        reference_contexts = [ref_ctx] if ref_ctx else []

        retrieved = retrieve_bm25(q, bm25, top_k=TOP_K)
        retrieved_indices = [idx for _, idx in retrieved]
        ctx_texts = [chunks_df.iloc[i]["texto"] for i in retrieved_indices]
        answer_s1 = ctx_texts[0] if ctx_texts else ""

        rows_s1.append(
            {
                "question": q,
                "answer": answer_s1,
                "contexts": ctx_texts,
                "ground_truth": gt,
                "reference_contexts": reference_contexts,
            }
        )

    df_ragas_s1 = pd.DataFrame(rows_s1)
    df_ragas_s1.to_parquet(PROCESSED_DIR / "ragas_input_s1.parquet", index=False)

    # Metadados de performance
    metadata_s1 = {
        "scenario": "S1",
        "k": TOP_K,
        "latency_mean_seconds": float(latency_mean_s1),
        "throughput_qps": float(throughput_s1),
        "memory_index_mb": float(mem_index_s1_mb),
        "num_chunks": int(len(chunks_df)),
        "num_questions": int(len(df_ragas_s1)),
    }
    with open(RESULTS_DIR / "s1_runtime_metadata.json", "w") as f:
        json.dump(metadata_s1, f, indent=4)

    print(f"\n[S1] Salvo: {len(df_ragas_s1)} questões processadas")
    print(f"[S1] Resultados salvos em: {PROCESSED_DIR / 'ragas_input_s1.parquet'}")
    print(f"[S1] Metadados salvos em: {RESULTS_DIR / 's1_runtime_metadata.json'}")


if __name__ == "__main__":
    main()
