#!/usr/bin/env python3
"""
EXPERIMENTO RAG CBMDF - S3
Híbrido BM25 + FAISS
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
import faiss
from sentence_transformers import SentenceTransformer


# Configuração de diretórios
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from modules.config import BASE_DIR, PROCESSED_DIR, GOLDSET_DIR
RESULTS_DIR = BASE_DIR / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 10
WEIGHT_BM25 = 0.5
WEIGHT_FAISS = 0.5

print(f"BASE_DIR: {BASE_DIR}")
print(f"PROCESSED_DIR: {PROCESSED_DIR}")
print(f"GOLDSET_DIR: {GOLDSET_DIR}")
print(f"RESULTS_DIR: {RESULTS_DIR}")


def tokenize(text: str):
    """Tokeniza texto em palavras."""
    if not isinstance(text, str):
        return []
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def retrieve_hybrid(
    query: str,
    bm25_index,
    embedder,
    faiss_index,
    top_k: int = TOP_K,
    w_bm25: float = WEIGHT_BM25,
    w_faiss: float = WEIGHT_FAISS,
):
    """Função de recuperação híbrida BM25 + FAISS."""
    # BM25 scores
    bm25_scores = bm25_index.get_scores(tokenize(query))
    bm25_top_idx = np.argsort(bm25_scores)[::-1][:top_k]

    # FAISS scores
    q_emb = embedder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    faiss_scores, faiss_idx = faiss_index.search(q_emb, top_k)
    faiss_scores = faiss_scores[0]
    faiss_idx = faiss_idx[0]

    # Combinar candidatos
    candidate_indices = sorted(set(bm25_top_idx.tolist()) | set(faiss_idx.tolist()))

    b_scores = np.array([bm25_scores[i] for i in candidate_indices], dtype=float)
    f_scores = np.array(
        [
            faiss_scores[np.where(faiss_idx == i)[0][0]] if i in faiss_idx else 0.0
            for i in candidate_indices
        ],
        dtype=float,
    )

    # Normalização min-max
    def minmax(arr):
        if arr.size == 0:
            return arr
        mn, mx = float(arr.min()), float(arr.max())
        if mx == mn:
            return np.zeros_like(arr)
        return (arr - mn) / (mx - mn)

    b_norm = minmax(b_scores)
    f_norm = minmax(f_scores)
    hybrid_scores = w_bm25 * b_norm + w_faiss * f_norm

    # Ordenar e retornar top_k
    order = np.argsort(hybrid_scores)[::-1][:top_k]
    final_indices = [candidate_indices[i] for i in order]
    final_scores = [float(hybrid_scores[i]) for i in order]

    return list(zip(final_scores, final_indices))


def main():
    # Carregar dados
    print("\n[S3] Carregando dados...")
    chunks_df = pd.read_parquet(PROCESSED_DIR / "chunks_fixed.parquet")
    gold_path = GOLDSET_DIR / "goldset.json"
    with open(gold_path, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
    gold_df = pd.DataFrame(gold_data)

    print(f"N chunks: {len(chunks_df)}")
    print(f"Questões no goldset: {len(gold_df)}")

    # Setup BM25
    print("\n[S3] Preparando BM25...")
    corpus_texts = chunks_df["texto"].tolist()
    tokenized_corpus = [tokenize(t) for t in corpus_texts]

    process = psutil.Process(os.getpid())
    gc.collect()
    mem_before_bm25 = process.memory_info().rss / (1024**2)
    print(f"[S3] Memória antes do índice BM25: {mem_before_bm25:.2f} MB")

    bm25 = BM25Okapi(tokenized_corpus)
    print(f"[S3] BM25 preparado com {len(corpus_texts)} chunks.")

    gc.collect()
    mem_after_bm25 = process.memory_info().rss / (1024**2)
    mem_index_bm25_mb = mem_after_bm25 - mem_before_bm25
    print(f"[S3] Memória depois do índice BM25: {mem_after_bm25:.2f} MB")
    print(f"[S3] Memória usada pelo índice BM25 (~): {mem_index_bm25_mb:.2f} MB")

    # Setup FAISS
    print("\n[S3] Carregando FAISS...")
    gc.collect()
    EMB_PATH_S2 = PROCESSED_DIR / "embeddings_s2_fixed.npy"
    INDEX_PATH_S2 = PROCESSED_DIR / "faiss_index_s2_fixed.index"

    emb_chunks_s2 = np.load(EMB_PATH_S2)
    index_s2 = faiss.read_index(str(INDEX_PATH_S2))

    embedder_s2 = SentenceTransformer(
        "intfloat/multilingual-e5-small",
        device="cpu",
    )

    print(f"[S3] FAISS carregado com {index_s2.ntotal} vetores.")

    # Processar questões
    print("\n[S3] Processando questões e gerando resultados...")
    TOP_K_INIT = TOP_K
    latencias_s3 = []
    t0_total = time.perf_counter()
    rows_s3 = []

    for _, r in tqdm(gold_df.iterrows(), total=len(gold_df), desc="S3 - Hybrid"):
        q = r["question"]
        gt = r["ground_truth"]
        # Extrair reference_contexts do metadata para cálculo de context_precision e context_recall
        metadata = r.get("metadata", {})
        if isinstance(metadata, dict):
            ref_ctx = metadata.get("context", "")
        else:
            ref_ctx = ""
        reference_contexts = [ref_ctx] if ref_ctx else []

        t0 = time.perf_counter()
        retrieved = retrieve_hybrid(q, bm25, embedder_s2, index_s2, top_k=TOP_K_INIT)
        t1 = time.perf_counter()

        latencias_s3.append(t1 - t0)

        retrieved_indices = [idx for _, idx in retrieved]
        ctxs = [chunks_df.iloc[idx]["texto"] for idx in retrieved_indices]
        answer = ctxs[0] if ctxs else ""

        rows_s3.append(
            {
                "question": q,
                "answer": answer,
                "contexts": ctxs,
                "ground_truth": gt,
                "reference_contexts": reference_contexts,
            }
        )

    t1_total = time.perf_counter()
    lat_media_s3 = float(np.mean(latencias_s3))
    throughput_s3 = len(gold_df) / (t1_total - t0_total)

    df_ragas_s3 = pd.DataFrame(rows_s3)
    df_ragas_s3.to_parquet(PROCESSED_DIR / "ragas_input_s3.parquet", index=False)

    # Metadados de performance
    metadata_s3 = {
        "scenario": "S3",
        "k_initial": TOP_K_INIT,
        "k_rerank": 0,
        "latency_mean_seconds": lat_media_s3,
        "throughput_qps": float(throughput_s3),
        "memory_index_mb": float(mem_index_bm25_mb),
        "faiss_index_size_mb": float((INDEX_PATH_S2.stat().st_size / (1024**2))),
        "num_chunks": len(chunks_df),
        "num_questions": len(df_ragas_s3),
    }
    with open(RESULTS_DIR / "s3_runtime_metadata.json", "w") as f:
        json.dump(metadata_s3, f, indent=4)

    print(f"\n[S3] Salvo: {len(df_ragas_s3)} questões processadas")
    print(f"[S3] Latência média (s): {lat_media_s3:.4f}")
    print(f"[S3] Throughput (qps): {throughput_s3:.3f}")
    print(f"[S3] Memória do índice BM25: {mem_index_bm25_mb:.2f} MB")
    print(
        f"[S3] Tamanho do índice FAISS: {INDEX_PATH_S2.stat().st_size / (1024**2):.2f} MB"
    )
    print(f"[S3] Resultados salvos em: {PROCESSED_DIR / 'ragas_input_s3.parquet'}")
    print(f"[S3] Metadados salvos em: {RESULTS_DIR / 's3_runtime_metadata.json'}")


if __name__ == "__main__":
    main()
