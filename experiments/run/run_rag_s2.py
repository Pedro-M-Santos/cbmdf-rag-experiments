#!/usr/bin/env python3
"""
EXPERIMENTO RAG CBMDF - S2
Busca Semântica (FAISS)
"""

from pathlib import Path
import pandas as pd
import numpy as np
import gc
import time
import json
import faiss
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm
import os

# Set environment variables before importing libraries to prevent multiprocessing conflicts
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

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


def retrieve_faiss(question: str, embedder, index, top_k: int = TOP_K):
    """Função de recuperação FAISS."""
    q_emb = embedder.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    scores, indices = index.search(q_emb, top_k)
    return list(zip(scores[0].tolist(), indices[0].tolist()))


def main():
    # Carregar dados
    print("\n[S2] Carregando dados...")
    chunks_df = pd.read_parquet(PROCESSED_DIR / "chunks_fixed.parquet")
    gold_path = GOLDSET_DIR / "goldset.json"
    with open(gold_path, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
    gold_df = pd.DataFrame(gold_data)

    print(f"N chunks: {len(chunks_df)}")
    print(f"Questões no goldset: {len(gold_df)}")

    # Setup FAISS
    print("\n[S2] Carregando índice FAISS...")
    gc.collect()

    EMB_PATH_S2 = PROCESSED_DIR / "embeddings_s2_fixed.npy"
    INDEX_PATH_S2 = PROCESSED_DIR / "faiss_index_s2_fixed.index"

    emb_chunks_s2 = np.load(EMB_PATH_S2)
    index_s2 = faiss.read_index(str(INDEX_PATH_S2))

    embedder_s2 = SentenceTransformer(
        "intfloat/multilingual-e5-small",
        device="cpu",
    )

    print(f"[S2] Embeddings carregados: {emb_chunks_s2.shape}")
    print(f"[S2] Índice FAISS carregado com {index_s2.ntotal} vetores.")

    # Medir latência
    print("\n[S2] Medindo latência...")
    questions = gold_df["question"].tolist()

    # Warmup
    for q in questions[:5]:
        _ = retrieve_faiss(q, embedder_s2, index_s2, top_k=TOP_K)

    lat_per_call_s2 = []
    t0 = time.perf_counter()
    for q in questions:
        t_q0 = time.perf_counter()
        _ = retrieve_faiss(q, embedder_s2, index_s2, top_k=TOP_K)
        t_q1 = time.perf_counter()
        lat_per_call_s2.append(t_q1 - t_q0)
    t1 = time.perf_counter()

    latency_mean_s2 = float(np.mean(lat_per_call_s2))
    throughput_s2 = len(questions) / (t1 - t0)

    print(f"[S2] Latência média (s): {latency_mean_s2:.4f}")
    print(f"[S2] Throughput (qps): {throughput_s2:.3f}")

    # Montar df_ragas_s2 e salvar
    print("\n[S2] Processando questões e gerando resultados...")
    rows_s2 = []
    for _, r in tqdm(
        gold_df.iterrows(), total=len(gold_df), desc="S2 - Montando df_ragas_s2"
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

        retrieved = retrieve_faiss(q, embedder_s2, index_s2, top_k=TOP_K)
        retrieved_indices = [idx for _, idx in retrieved]
        ctx_texts = [chunks_df.iloc[i]["texto"] for i in retrieved_indices]
        answer_s2 = ctx_texts[0] if ctx_texts else ""

        rows_s2.append(
            {
                "question": q,
                "answer": answer_s2,
                "contexts": ctx_texts,
                "ground_truth": gt,
                "reference_contexts": reference_contexts,
            }
        )

    df_ragas_s2 = pd.DataFrame(rows_s2)
    df_ragas_s2.to_parquet(PROCESSED_DIR / "ragas_input_s2.parquet", index=False)

    # Metadados de performance
    faiss_index_size_mb = (
        (INDEX_PATH_S2.stat().st_size / (1024**2)) if INDEX_PATH_S2.exists() else 0.0
    )
    metadata_s2 = {
        "scenario": "S2",
        "k": TOP_K,
        "latency_mean_seconds": float(latency_mean_s2),
        "throughput_qps": float(throughput_s2),
        "faiss_index_size_mb": float(faiss_index_size_mb),
        "num_chunks": int(len(chunks_df)),
        "num_questions": int(len(df_ragas_s2)),
    }
    with open(RESULTS_DIR / "s2_runtime_metadata.json", "w") as f:
        json.dump(metadata_s2, f, indent=4)

    print(f"\n[S2] Salvo: {len(df_ragas_s2)} questões processadas")
    print(f"[S2] Resultados salvos em: {PROCESSED_DIR / 'ragas_input_s2.parquet'}")
    print(f"[S2] Metadados salvos em: {RESULTS_DIR / 's2_runtime_metadata.json'}")


if __name__ == "__main__":
    main()
