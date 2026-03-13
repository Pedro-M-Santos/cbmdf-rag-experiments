#!/usr/bin/env python3
"""
EXPERIMENTO RAG CBMDF - S6a
BM25_pt + Qwen3-0.6B via llama.cpp (GGUF Q8, CPU-otimizado)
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

# Configurações do modelo (Q8 em vez de Q4)
# Arquivo local: Qwen_Qwen3-0.6B-Q8_0.gguf; se não existir, baixa de bartowski
MODEL_PATH = MODELS_DIR / "Qwen_Qwen3-0.6B-Q8_0.gguf"
HF_REPO = "bartowski/Qwen_Qwen3-0.6B-GGUF"
HF_FILENAME = "Qwen3-0.6B-Q8_0.gguf"
TOP_K_S6A = 3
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


def retrieve_bm25_pt(query: str, bm25_index, top_k: int = TOP_K_S6A):
    """Recuperação BM25 com tokenização PT."""
    scores = bm25_index.get_scores(tokenize_pt(query))
    idx = scores.argsort()[::-1][:top_k]
    return list(zip(scores[idx], idx))


def parse_output(text: str) -> str:
    """Remove tags de thinking do output."""
    if not isinstance(text, str):
        return ""
    return _THINK_RE.sub("", text).strip()


def ensure_model_path() -> Path:
    """Retorna caminho do modelo; se não existir localmente, baixa do Hugging Face."""
    if MODEL_PATH.exists():
        return MODEL_PATH
    try:
        from huggingface_hub import hf_hub_download

        print(f"[S6a] Baixando {HF_FILENAME} de {HF_REPO}...")
        path = hf_hub_download(
            repo_id=HF_REPO,
            filename=HF_FILENAME,
            local_dir=str(MODELS_DIR),
        )
        return Path(path)
    except Exception as e:
        raise FileNotFoundError(
            f"Modelo não encontrado em {MODEL_PATH} e falha ao baixar de {HF_REPO}: {e}. "
            "Baixe manualmente Qwen3-0.6B-Q8_0.gguf e coloque em models/ como qwen3-0.6b-q8_0.gguf"
        ) from e


def load_model(model_path: Path | None = None):
    """Carrega modelo via llama.cpp."""
    path = model_path or ensure_model_path()
    llm = Llama(
        model_path=str(path),
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        verbose=False,
    )
    return llm


def generate_s6a(
    question: str,
    contexts: list[str],
    llm: Llama,
    max_new_tokens: int = MAX_NEW_TOKENS,
    debug: bool = False,
):
    """Gera resposta usando llama.cpp."""
    prompt = build_chatml_prompt(question, contexts)

    if debug:
        print(f"[S6a] prompt_len = {len(prompt)}")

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
        print(f"[S6a] gen_time_s = {t1 - t0:.2f}")
        print("[S6a] answer =", answer)

    return answer


def test_routine():
    """Rotina de teste com 1 questão."""
    print("\n[S6a] Carregando dados para teste...")
    chunks_df = pd.read_parquet(PROCESSED_DIR / "chunks_fixed.parquet")
    gold_path = GOLDSET_DIR / "goldset.json"
    with open(gold_path, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
    gold_df = pd.DataFrame(gold_data)

    print(f"N chunks: {len(chunks_df)}")
    print(f"Questões no goldset: {len(gold_df)}")

    # Setup BM25 PT
    print("\n[S6a] Preparando BM25 PT...")
    tokenized_corpus = [tokenize_pt(t) for t in chunks_df["texto"].tolist()]
    bm25_pt = BM25Okapi(tokenized_corpus)
    print(f"[S6a] BM25 PT preparado com {len(chunks_df)} chunks.")

    # Carregar modelo via llama.cpp (baixa do HF se necessário)
    print(f"\n[S6a] Carregando modelo: {MODEL_PATH}")
    gc.collect()
    llm = load_model()
    print(f"[S6a] Modelo carregado via llama.cpp")

    # Processar 1 questão de teste
    n_questions = 1
    print(f"\n[S6a] Processando {n_questions} questão(ões) de teste...")
    latencias = []
    t0_total = time.perf_counter()
    rows = []

    for _, r in tqdm(
        gold_df[:n_questions].iterrows(), total=n_questions, desc="S6a - Teste"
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
        retrieved = retrieve_bm25_pt(q, bm25_pt, top_k=TOP_K_S6A)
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
        answer = generate_s6a(q, ctxs, llm, debug=True)
        print(f"answer: {answer}")
        t1 = time.perf_counter()
        print(f"time: {t1 - t0}")
        latencias.append(t1 - t0)

        rows.append(
            {
                "question": q,
                "answer": answer,
                "contexts": ctxs,
                "ground_truth": gt,
                "reference_contexts": reference_contexts,
            }
        )

    t1_total = time.perf_counter()
    lat_media = float(np.mean(latencias))
    throughput = len(rows) / (t1_total - t0_total)

    print(f"\n[S6a] Teste concluído: {len(rows)} questões processadas")
    print(f"[S6a] Latência média (s): {lat_media:.4f}")
    print(f"[S6a] Throughput (qps): {throughput:.3f}")


def main():
    print("\n[S6a] Carregando dados...")
    chunks_df = pd.read_parquet(PROCESSED_DIR / "chunks_fixed.parquet")
    gold_path = GOLDSET_DIR / "goldset.json"
    with open(gold_path, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
    gold_df = pd.DataFrame(gold_data)

    print(f"N chunks: {len(chunks_df)}")
    print(f"Questões no goldset: {len(gold_df)}")

    # Setup BM25 PT
    print("\n[S6a] Preparando BM25 PT...")
    tokenized_corpus = [tokenize_pt(t) for t in chunks_df["texto"].tolist()]
    bm25_pt = BM25Okapi(tokenized_corpus)
    print(f"[S6a] BM25 PT preparado com {len(chunks_df)} chunks.")

    # Carregar modelo via llama.cpp (baixa do HF se necessário)
    print(f"\n[S6a] Carregando modelo: {MODEL_PATH}")
    gc.collect()
    llm = load_model()
    print(f"[S6a] Modelo carregado via llama.cpp")

    # Processar questões
    print("\n[S6a] Processando questões e gerando resultados...")
    latencias = []
    t0_total = time.perf_counter()
    rows = []

    for _, r in tqdm(
        gold_df.iterrows(),
        total=len(gold_df),
        desc="S6a - BM25_pt + Qwen3-0.6B-Q8 (llama.cpp)",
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
        retrieved = retrieve_bm25_pt(q, bm25_pt, top_k=TOP_K_S6A)
        retrieved_indices = [idx for _, idx in retrieved]
        ctxs = [chunks_df.iloc[i]["texto"] for i in retrieved_indices]

        # Generation
        answer = generate_s6a(q, ctxs, llm, debug=False)
        print(f"answer: {answer}")
        t1 = time.perf_counter()
        print(f"time: {t1 - t0}")
        latencias.append(t1 - t0)

        rows.append(
            {
                "question": q,
                "answer": answer,
                "contexts": ctxs,
                "ground_truth": gt,
                "reference_contexts": reference_contexts,
            }
        )

    t1_total = time.perf_counter()
    lat_media = float(np.mean(latencias))
    throughput = len(gold_df) / (t1_total - t0_total)

    df_ragas = pd.DataFrame(rows)
    df_ragas.to_parquet(PROCESSED_DIR / "ragas_input_s6a.parquet", index=False)

    # Metadados de performance
    metadata = {
        "scenario": "S6A",
        "model": str(MODEL_PATH.name),
        "backend": "llama.cpp",
        "quantization": "Q8_0",
        "k_retrieval": TOP_K_S6A,
        "max_new_tokens": MAX_NEW_TOKENS,
        "n_ctx": N_CTX,
        "n_threads": N_THREADS,
        "latency_mean_seconds": lat_media,
        "throughput_qps": float(throughput),
        "num_chunks": len(chunks_df),
        "num_questions": len(df_ragas),
    }
    with open(RESULTS_DIR / "s6a_runtime_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"\n[S6a] Salvo: {len(df_ragas)} questões processadas")
    print(f"[S6a] Latência média (s): {lat_media:.4f}")
    print(f"[S6a] Throughput (qps): {throughput:.3f}")
    print(f"[S6a] Resultados salvos em: {PROCESSED_DIR / 'ragas_input_s6a.parquet'}")
    print(f"[S6a] Metadados salvos em: {RESULTS_DIR / 's6a_runtime_metadata.json'}")


if __name__ == "__main__":
    # test_routine()  # Descomente para rodar apenas 1 questão de teste
    main()  # Rotina principal para todo o goldset
