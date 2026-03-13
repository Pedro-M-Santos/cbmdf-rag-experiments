#!/usr/bin/env python3
"""
EXPERIMENTO RAG CBMDF - S5
BM25_pt + ChatGPT 4.1 (via API OpenAI)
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
import os
from openai import OpenAI
from openai import RateLimitError
from dotenv import load_dotenv
from prompts import SYSTEM_PROMPT, build_user_prompt, DEFAULT_NO_ANSWER

load_dotenv()

# Configuração de diretórios
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from modules.config import BASE_DIR, PROCESSED_DIR, GOLDSET_DIR
RESULTS_DIR = BASE_DIR / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Configurações
OPENAI_MODEL = "gpt-4o-mini"
TOP_K_S5 = 3
MAX_TOKENS = 500
DELAY_BETWEEN_REQUESTS = (
    0.5  # Delay em segundos entre requisições para evitar rate limit
)

print(f"BASE_DIR: {BASE_DIR}")
print(f"PROCESSED_DIR: {PROCESSED_DIR}")
print(f"GOLDSET_DIR: {GOLDSET_DIR}")
print(f"RESULTS_DIR: {RESULTS_DIR}")

# Stopwords em português
PT_STOP = set(
    """
a o os as um uma uns umas de do da dos das em no na nos nas por para com sem ao aos à às e ou que
""".split()
)


def tokenize_pt(text: str):
    """Tokenização em português com remoção de stopwords."""
    if not isinstance(text, str):
        return []
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    toks = re.findall(r"[a-z0-9]+", text)
    return [t for t in toks if t not in PT_STOP and len(t) > 2]


def retrieve_bm25_pt(query: str, bm25_index, top_k: int = TOP_K_S5):
    """Recuperação BM25 com tokenização PT."""
    scores = bm25_index.get_scores(tokenize_pt(query))
    idx = scores.argsort()[::-1][:top_k]
    return list(zip(scores[idx], idx))


def generate_s5_chatgpt(
    question: str, contexts: list[str], client: OpenAI, debug: bool = False
):
    """Gera resposta usando ChatGPT via API OpenAI com retry para rate limits."""
    system = SYSTEM_PROMPT
    user = build_user_prompt(question, contexts)

    # Retry com backoff exponencial para rate limits
    max_retries = 5
    base_delay = 1.0  # segundos

    for attempt in range(max_retries):
        try:
            t0 = time.perf_counter()
            response = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=MAX_TOKENS,
                temperature=0.3,
            )
            t1 = time.perf_counter()

            answer = response.choices[0].message.content.strip()
            if not answer:
                answer = DEFAULT_NO_ANSWER

            if debug:
                print(f"[S5] gen_time_s = {t1 - t0:.2f}")
                print("[S5] answer =", answer)

            return answer

        except RateLimitError as e:
            if attempt < max_retries - 1:
                # Backoff exponencial: 1s, 2s, 4s, 8s, 16s
                delay = base_delay * (2**attempt)
                print(
                    f"[S5] Rate limit atingido. Aguardando {delay:.1f}s antes de tentar novamente... (tentativa {attempt + 1}/{max_retries})"
                )
                time.sleep(delay)
            else:
                print(f"[S5] Erro: Rate limit após {max_retries} tentativas.")
                raise
        except Exception as e:
            # Para outros erros, re-raise imediatamente
            print(f"[S5] Erro inesperado: {e}")
            raise


def test_routine():
    """Rotina de teste com 3 questões."""
    print("\n[S5] Carregando dados para teste...")
    chunks_df = pd.read_parquet(PROCESSED_DIR / "chunks_fixed.parquet")
    gold_path = GOLDSET_DIR / "goldset.json"
    with open(gold_path, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
    gold_df = pd.DataFrame(gold_data)

    print(f"N chunks: {len(chunks_df)}")
    print(f"Questões no goldset: {len(gold_df)}")

    # Setup BM25 PT
    print("\n[S5] Preparando BM25 PT...")
    tokenized_corpus = [tokenize_pt(t) for t in chunks_df["texto"].tolist()]
    bm25_pt = BM25Okapi(tokenized_corpus)
    print(f"[S5] BM25 PT preparado com {len(chunks_df)} chunks.")

    # Setup OpenAI client
    print("\n[S5] Configurando cliente OpenAI...")
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    print(f"[S5] Cliente OpenAI configurado | modelo: {OPENAI_MODEL}")

    # Processar 3 questões de teste
    print("\n[S5] Processando 3 questões de teste...")
    latencias_s5 = []
    t0_total = time.perf_counter()
    rows_s5 = []

    for _, r in tqdm(gold_df[:3].iterrows(), total=3, desc="S5 - Teste"):
        q = r["question"]
        gt = r["ground_truth"]
        # Extrair reference_contexts do metadata para cálculo de context_precision e context_recall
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
        retrieved = retrieve_bm25_pt(q, bm25_pt, top_k=TOP_K_S5)
        retrieved_indices = [idx for _, idx in retrieved]
        ctxs = [chunks_df.iloc[i]["texto"] for i in retrieved_indices]
        # Generation
        answer = generate_s5_chatgpt(q, ctxs, client, debug=False)
        print(f"answer: {answer}")
        t1 = time.perf_counter()
        print(f"time: {t1 - t0}")
        latencias_s5.append(t1 - t0)

        rows_s5.append(
            {
                "question": q,
                "answer": answer,
                "contexts": ctxs,
                "ground_truth": gt,
                "reference_contexts": reference_contexts,
            }
        )

        # Pequeno delay para evitar rate limit
        time.sleep(DELAY_BETWEEN_REQUESTS)

    t1_total = time.perf_counter()
    lat_media_s5 = float(np.mean(latencias_s5))
    throughput_s5 = len(rows_s5) / (t1_total - t0_total)

    print(f"\n[S5] Teste concluído: {len(rows_s5)} questões processadas")
    print(f"[S5] Latência média (s): {lat_media_s5:.4f}")
    print(f"[S5] Throughput (qps): {throughput_s5:.3f}")


def main():
    print("\n[S5] Carregando dados...")
    chunks_df = pd.read_parquet(PROCESSED_DIR / "chunks_fixed.parquet")
    gold_path = GOLDSET_DIR / "goldset.json"
    with open(gold_path, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
    gold_df = pd.DataFrame(gold_data)

    print(f"N chunks: {len(chunks_df)}")
    print(f"Questões no goldset: {len(gold_df)}")

    # Setup BM25 PT
    print("\n[S5] Preparando BM25 PT...")
    tokenized_corpus = [tokenize_pt(t) for t in chunks_df["texto"].tolist()]
    bm25_pt = BM25Okapi(tokenized_corpus)
    print(f"[S5] BM25 PT preparado com {len(chunks_df)} chunks.")

    # Setup OpenAI client
    print("\n[S5] Configurando cliente OpenAI...")
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    print(f"[S5] Cliente OpenAI configurado | modelo: {OPENAI_MODEL}")

    # Processar questões
    print("\n[S5] Processando questões e gerando resultados...")
    latencias_s5 = []
    t0_total = time.perf_counter()
    rows_s5 = []

    for _, r in tqdm(
        gold_df.iterrows(), total=len(gold_df), desc="S5 - BM25 + ChatGPT"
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

        print(f"question: {q}")
        print(f"ground_truth: {gt}")
        t0 = time.perf_counter()

        # Retrieval
        retrieved = retrieve_bm25_pt(q, bm25_pt, top_k=TOP_K_S5)
        retrieved_indices = [idx for _, idx in retrieved]
        ctxs = [chunks_df.iloc[i]["texto"] for i in retrieved_indices]
        # Generation
        answer = generate_s5_chatgpt(q, ctxs, client, debug=False)
        print(f"answer: {answer}")
        t1 = time.perf_counter()
        print(f"time: {t1 - t0}")
        latencias_s5.append(t1 - t0)

        rows_s5.append(
            {
                "question": q,
                "answer": answer,
                "contexts": ctxs,
                "ground_truth": gt,
                "reference_contexts": reference_contexts,
            }
        )

        # Pequeno delay para evitar rate limit
        time.sleep(DELAY_BETWEEN_REQUESTS)

    t1_total = time.perf_counter()
    lat_media_s5 = float(np.mean(latencias_s5))
    throughput_s5 = len(gold_df) / (t1_total - t0_total)

    df_ragas_s5 = pd.DataFrame(rows_s5)
    df_ragas_s5.to_parquet(PROCESSED_DIR / "ragas_input_s5.parquet", index=False)

    # Metadados de performance
    metadata_s5 = {
        "scenario": "S5",
        "model": OPENAI_MODEL,
        "k_retrieval": TOP_K_S5,
        "max_tokens": MAX_TOKENS,
        "latency_mean_seconds": lat_media_s5,
        "throughput_qps": float(throughput_s5),
        "num_chunks": len(chunks_df),
        "num_questions": len(df_ragas_s5),
    }
    with open(RESULTS_DIR / "s5_runtime_metadata.json", "w") as f:
        json.dump(metadata_s5, f, indent=4)

    print(f"\n[S5] Salvo: {len(df_ragas_s5)} questões processadas")
    print(f"[S5] Latência média (s): {lat_media_s5:.4f}")
    print(f"[S5] Throughput (qps): {throughput_s5:.3f}")
    print(f"[S5] Resultados salvos em: {PROCESSED_DIR / 'ragas_input_s5.parquet'}")
    print(f"[S5] Metadados salvos em: {RESULTS_DIR / 's5_runtime_metadata.json'}")


if __name__ == "__main__":
    # test_routine()  # Descomente para rodar apenas 3 questões de teste
    main()  # Rotina principal para todo o goldset
