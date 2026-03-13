#!/usr/bin/env python3
"""
EXPERIMENTO RAG CBMDF - S7
BM25_pt + Qwen3-1.7B via llama.cpp (GGUF, CPU-otimizado)
"""

from pathlib import Path
import pandas as pd
import numpy as np
import gc
import time
import json
import re
import unicodedata
from tqdm.auto import tqdm
from rank_bm25 import BM25Okapi
from llama_cpp import Llama
from prompts import build_chatml_prompt, DEFAULT_NO_ANSWER

# Configuração de diretórios
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from modules.config import BASE_DIR, PROCESSED_DIR, GOLDSET_DIR
RESULTS_DIR = BASE_DIR / "experiments" / "results"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Configurações do modelo
MODEL_PATH = MODELS_DIR / "Qwen_Qwen3-1.7B-Q4_K_M.gguf"
TOP_K_S7 = 3
MAX_NEW_TOKENS = 500
N_CTX = 4096  # Contexto máximo
N_THREADS = 4  # Threads para CPU

# Configurações de geração
GEN_CFG = dict(temperature=0.3, top_p=0.9, repeat_penalty=1.2)

print(f"BASE_DIR: {BASE_DIR}")
print(f"PROCESSED_DIR: {PROCESSED_DIR}")
print(f"GOLDSET_DIR: {GOLDSET_DIR}")
print(f"RESULTS_DIR: {RESULTS_DIR}")
print(f"MODEL_PATH: {MODEL_PATH}")

# Stopwords em português
PT_STOP = set(
    """
a o os as um uma uns umas de do da dos das em no na nos nas por para com sem ao aos à às e ou que
""".split()
)

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def tokenize_pt(text: str):
    """Tokenização em português com remoção de stopwords."""
    if not isinstance(text, str):
        return []
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    toks = re.findall(r"[a-z0-9]+", text)
    return [t for t in toks if t not in PT_STOP and len(t) > 2]


def retrieve_bm25_pt(query: str, bm25_index, top_k: int = TOP_K_S7):
    """Recuperação BM25 com tokenização PT."""
    scores = bm25_index.get_scores(tokenize_pt(query))
    idx = scores.argsort()[::-1][:top_k]
    return list(zip(scores[idx], idx))


def parse_output(text: str) -> str:
    """Remove tags de thinking do output."""
    if not isinstance(text, str):
        return ""
    return _THINK_RE.sub("", text).strip()


def load_model(model_path: Path = MODEL_PATH):
    """Carrega modelo via llama.cpp."""
    llm = Llama(
        model_path=str(model_path),
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        verbose=False,
    )
    return llm


def generate_s7(
    question: str,
    contexts: list[str],
    llm: Llama,
    max_new_tokens: int = MAX_NEW_TOKENS,
    debug: bool = False,
):
    """Gera resposta usando llama.cpp."""
    prompt = build_chatml_prompt(question, contexts)

    if debug:
        print(f"[S7] prompt_len = {len(prompt)}")

    t0 = time.perf_counter()
    output = llm(
        prompt,
        max_tokens=max_new_tokens,
        stop=["<|im_end|>", "<|im_start|>"],
        echo=False,
        **GEN_CFG,
    )
    t1 = time.perf_counter()

    answer = output["choices"][0]["text"].strip()
    answer = parse_output(answer)

    if not answer:
        answer = DEFAULT_NO_ANSWER

    if debug:
        print(f"[S7] gen_time_s = {t1 - t0:.2f}")
        print("[S7] answer =", answer)

    return answer


def test_routine():
    """Rotina de teste com 1 questão."""
    print("\n[S7] Carregando dados para teste...")
    chunks_df = pd.read_parquet(PROCESSED_DIR / "chunks_fixed.parquet")
    gold_path = GOLDSET_DIR / "goldset.json"
    with open(gold_path, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
    gold_df = pd.DataFrame(gold_data)

    print(f"N chunks: {len(chunks_df)}")
    print(f"Questões no goldset: {len(gold_df)}")

    # Setup BM25 PT
    print("\n[S7] Preparando BM25 PT...")
    tokenized_corpus = [tokenize_pt(t) for t in chunks_df["texto"].tolist()]
    bm25_pt = BM25Okapi(tokenized_corpus)
    print(f"[S7] BM25 PT preparado com {len(chunks_df)} chunks.")

    # Carregar modelo via llama.cpp
    print(f"\n[S7] Carregando modelo: {MODEL_PATH}")
    gc.collect()
    llm = load_model(MODEL_PATH)
    print(f"[S7] Modelo carregado via llama.cpp")

    # Processar 1 questão de teste
    n_questions = 1
    print(f"\n[S7] Processando {n_questions} questão(ões) de teste...")
    latencias_s7 = []
    t0_total = time.perf_counter()
    rows_s7 = []

    for _, r in tqdm(
        gold_df[:n_questions].iterrows(), total=n_questions, desc="S7 - Teste"
    ):
        q = r["question"]
        gt = r["ground_truth"]
        metadata = r.get("metadata", {})
        if isinstance(metadata, dict):
            ref_ctx = metadata.get("context", "")
        else:
            ref_ctx = ""
        reference_contexts = [ref_ctx] if ref_ctx else []

        print(f"question: {q}")
        print(f"ground_truth: {gt}")
        t0 = time.perf_counter()

        # Retrieval
        retrieved = retrieve_bm25_pt(q, bm25_pt, top_k=TOP_K_S7)
        retrieved_indices = [idx for _, idx in retrieved]
        complete_ctxs = chunks_df.iloc[retrieved_indices]

        with pd.option_context(
            "display.max_columns",
            None,
            "display.max_colwidth",
            100,
            "display.width",
            None,
            "display.max_rows",
            10,
        ):
            print(f"\ncomplete_ctxs ({len(complete_ctxs)} chunks):")
            print(complete_ctxs[["arquivo", "texto"]].to_string())

        ctxs = complete_ctxs["texto"].tolist()

        # Generation
        answer = generate_s7(q, ctxs, llm, debug=True)
        print(f"answer: {answer}")
        t1 = time.perf_counter()
        print(f"time: {t1 - t0}")
        latencias_s7.append(t1 - t0)

        rows_s7.append(
            {
                "question": q,
                "answer": answer,
                "contexts": ctxs,
                "ground_truth": gt,
                "reference_contexts": reference_contexts,
            }
        )

    t1_total = time.perf_counter()
    lat_media_s7 = float(np.mean(latencias_s7))
    throughput_s7 = len(rows_s7) / (t1_total - t0_total)

    print(f"\n[S7] Teste concluído: {len(rows_s7)} questões processadas")
    print(f"[S7] Latência média (s): {lat_media_s7:.4f}")
    print(f"[S7] Throughput (qps): {throughput_s7:.3f}")


def main():
    print("\n[S7] Carregando dados...")
    chunks_df = pd.read_parquet(PROCESSED_DIR / "chunks_fixed.parquet")
    gold_path = GOLDSET_DIR / "goldset.json"
    with open(gold_path, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
    gold_df = pd.DataFrame(gold_data)

    print(f"N chunks: {len(chunks_df)}")
    print(f"Questões no goldset: {len(gold_df)}")

    # Setup BM25 PT
    print("\n[S7] Preparando BM25 PT...")
    tokenized_corpus = [tokenize_pt(t) for t in chunks_df["texto"].tolist()]
    bm25_pt = BM25Okapi(tokenized_corpus)
    print(f"[S7] BM25 PT preparado com {len(chunks_df)} chunks.")

    # Carregar modelo via llama.cpp
    print(f"\n[S7] Carregando modelo: {MODEL_PATH}")
    gc.collect()
    llm = load_model(MODEL_PATH)
    print(f"[S7] Modelo carregado via llama.cpp")

    # Processar questões
    print("\n[S7] Processando questões e gerando resultados...")
    latencias_s7 = []
    t0_total = time.perf_counter()
    rows_s7 = []

    for _, r in tqdm(
        gold_df.iterrows(),
        total=len(gold_df),
        desc="S7 - BM25_pt + Qwen3-1.7B (llama.cpp)",
    ):
        q = r["question"]
        gt = r["ground_truth"]
        metadata = r.get("metadata", {})
        if isinstance(metadata, dict):
            ref_ctx = metadata.get("context", "")
        else:
            ref_ctx = ""
        reference_contexts = [ref_ctx] if ref_ctx else []

        print(f"question: {q}")
        print(f"ground_truth: {gt}")
        t0 = time.perf_counter()

        # Retrieval
        retrieved = retrieve_bm25_pt(q, bm25_pt, top_k=TOP_K_S7)
        retrieved_indices = [idx for _, idx in retrieved]
        ctxs = [chunks_df.iloc[i]["texto"] for i in retrieved_indices]

        # Generation
        answer = generate_s7(q, ctxs, llm, debug=False)
        print(f"answer: {answer}")
        t1 = time.perf_counter()
        print(f"time: {t1 - t0}")
        latencias_s7.append(t1 - t0)

        rows_s7.append(
            {
                "question": q,
                "answer": answer,
                "contexts": ctxs,
                "ground_truth": gt,
                "reference_contexts": reference_contexts,
            }
        )

    t1_total = time.perf_counter()
    lat_media_s7 = float(np.mean(latencias_s7))
    throughput_s7 = len(gold_df) / (t1_total - t0_total)

    df_ragas_s7 = pd.DataFrame(rows_s7)
    df_ragas_s7.to_parquet(PROCESSED_DIR / "ragas_input_s7.parquet", index=False)

    # Metadados de performance
    metadata_s7 = {
        "scenario": "S7",
        "model": str(MODEL_PATH.name),
        "backend": "llama.cpp",
        "k_retrieval": TOP_K_S7,
        "max_new_tokens": MAX_NEW_TOKENS,
        "n_ctx": N_CTX,
        "n_threads": N_THREADS,
        "latency_mean_seconds": lat_media_s7,
        "throughput_qps": float(throughput_s7),
        "num_chunks": len(chunks_df),
        "num_questions": len(df_ragas_s7),
    }
    with open(RESULTS_DIR / "s7_runtime_metadata.json", "w") as f:
        json.dump(metadata_s7, f, indent=4)

    print(f"\n[S7] Salvo: {len(df_ragas_s7)} questões processadas")
    print(f"[S7] Latência média (s): {lat_media_s7:.4f}")
    print(f"[S7] Throughput (qps): {throughput_s7:.3f}")
    print(f"[S7] Resultados salvos em: {PROCESSED_DIR / 'ragas_input_s7.parquet'}")
    print(f"[S7] Metadados salvos em: {RESULTS_DIR / 's7_runtime_metadata.json'}")


if __name__ == "__main__":
    # test_routine()  # Descomente para rodar apenas 1 questão de teste
    main()  # Rotina principal para todo o goldset
