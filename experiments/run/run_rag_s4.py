#!/usr/bin/env python3
"""
EXPERIMENTO RAG CBMDF - S4
BM25_pt + Qwen3-0.6B (CPU-friendly, determinístico)
"""

from pathlib import Path
import pandas as pd
import numpy as np
import gc
import time
import json
import re
import unicodedata
import torch
from tqdm.auto import tqdm
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModelForCausalLM
from prompts import build_messages, DEFAULT_NO_ANSWER

# Configuração de diretórios
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from modules.config import BASE_DIR, PROCESSED_DIR, GOLDSET_DIR
RESULTS_DIR = BASE_DIR / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Configurações do modelo
QWEN_MODEL = "Qwen/Qwen3-0.6B"
ENABLE_THINKING = False
TOP_K_S4 = 3
MAX_NEW_TOKENS = 500
# Usar sampling com temperatura baixa para evitar loops repetitivos
GEN_CFG = dict(do_sample=True, temperature=0.3, top_p=0.9, repetition_penalty=1.2)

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

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def tokenize_pt(text: str):
    """Tokenização em português com remoção de stopwords."""
    if not isinstance(text, str):
        return []
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    toks = re.findall(r"[a-z0-9]+", text)
    return [t for t in toks if t not in PT_STOP and len(t) > 2]


def retrieve_bm25_pt(query: str, bm25_index, top_k: int = 5):
    """Recuperação BM25 com tokenização PT."""
    scores = bm25_index.get_scores(tokenize_pt(query))
    idx = scores.argsort()[::-1][:top_k]
    return list(zip(scores[idx], idx))


def parse_qwen3_output(text: str) -> str:
    """Remove tags de thinking do output do Qwen3."""
    if not isinstance(text, str):
        return ""
    return _THINK_RE.sub("", text).strip()


def load_qwen3(model_name: str = QWEN_MODEL):
    """Carrega modelo Qwen3."""
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,  # CPU usa float32
    )
    mdl.eval()
    return tok, mdl


@torch.inference_mode()
def generate_s4_qwen3(
    question: str,
    contexts: list[str],
    tok,
    mdl,
    max_new_tokens: int = MAX_NEW_TOKENS,
    debug: bool = False,
):
    """Gera resposta usando Qwen3."""
    messages = build_messages(question, contexts)

    text = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=ENABLE_THINKING,
    )

    if debug:
        print("[S4] tokens_prompt =", len(tok.encode(text)))

    # Sem truncation para não cortar contextos
    model_inputs = tok([text], return_tensors="pt", truncation=False, padding=False)
    # Mover para o device correto (MPS para Mac ou CUDA)
    if torch.backends.mps.is_available() or torch.cuda.is_available():
        model_inputs = {k: v.to(mdl.device) for k, v in model_inputs.items()}

    # Configurar stop tokens para evitar geração infinita
    stop_tokens = []
    if tok.eos_token_id:
        stop_tokens.append(tok.eos_token_id)
    if tok.pad_token_id:
        stop_tokens.append(tok.pad_token_id)

    t0 = time.perf_counter()
    generated_ids = mdl.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        eos_token_id=stop_tokens[0] if stop_tokens else None,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
        **GEN_CFG,
    )
    t1 = time.perf_counter()

    gen_only = generated_ids[0][len(model_inputs["input_ids"][0]) :]
    out = tok.decode(gen_only, skip_special_tokens=True)
    out = parse_qwen3_output(out)

    out = out.strip() or DEFAULT_NO_ANSWER

    if debug:
        print(f"[S4] gen_time_s = {t1 - t0:.2f}")
        print("[S4] answer =", out)

    return out


def test_routine():
    """Rotina de teste com 3 questões."""
    # Carregar dados
    print("\n[S4] Carregando dados para teste...")
    chunks_df = pd.read_parquet(PROCESSED_DIR / "chunks_fixed.parquet")
    gold_path = GOLDSET_DIR / "goldset.json"
    with open(gold_path, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
    gold_df = pd.DataFrame(gold_data)

    print(f"N chunks: {len(chunks_df)}")
    print(f"Questões no goldset: {len(gold_df)}")

    # Setup BM25 PT
    print("\n[S4] Preparando BM25 PT...")
    tokenized_corpus = [tokenize_pt(t) for t in chunks_df["texto"].tolist()]
    bm25_pt = BM25Okapi(tokenized_corpus)
    print(f"[S4] BM25 PT preparado com {len(chunks_df)} chunks.")

    # Carregar modelo Qwen3
    print("\n[S4] Carregando modelo Qwen3...")
    gc.collect()
    tok_s4, mdl_s4 = load_qwen3(QWEN_MODEL)
    print(
        f"[S4] Modelo carregado: {QWEN_MODEL} | thinking: {ENABLE_THINKING} | device: {mdl_s4.device}"
    )

    # Processar 3 questões de teste
    n_questions = 1
    print(f"\n[S4] Processando {n_questions} questões de teste...")
    latencias_s4 = []
    t0_total = time.perf_counter()
    rows_s4 = []

    for _, r in tqdm(
        gold_df[:n_questions].iterrows(), total=n_questions, desc="S4 - Teste"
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
        retrieved = retrieve_bm25_pt(q, bm25_pt, top_k=TOP_K_S4)
        retrieved_indices = [idx for _, idx in retrieved]
        complete_ctxs = chunks_df.iloc[retrieved_indices]

        # Configurar pandas para mostrar mais conteúdo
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
        answer = generate_s4_qwen3(q, ctxs, tok_s4, mdl_s4, debug=False)
        print(f"answer: {answer}")
        t1 = time.perf_counter()
        print(f"time: {t1 - t0}")
        latencias_s4.append(t1 - t0)

        rows_s4.append(
            {
                "question": q,
                "answer": answer,
                "contexts": ctxs,
                "ground_truth": gt,
                "reference_contexts": reference_contexts,
            }
        )

    t1_total = time.perf_counter()
    lat_media_s4 = float(np.mean(latencias_s4))
    throughput_s4 = len(rows_s4) / (t1_total - t0_total)

    print(f"\n[S4] Teste concluído: {len(rows_s4)} questões processadas")
    print(f"[S4] Latência média (s): {lat_media_s4:.4f}")
    print(f"[S4] Throughput (qps): {throughput_s4:.3f}")


def main():
    # Carregar dados
    print("\n[S4] Carregando dados...")
    chunks_df = pd.read_parquet(PROCESSED_DIR / "chunks_fixed.parquet")
    gold_path = GOLDSET_DIR / "goldset.json"
    with open(gold_path, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
    gold_df = pd.DataFrame(gold_data)

    print(f"N chunks: {len(chunks_df)}")
    print(f"Questões no goldset: {len(gold_df)}")

    # Setup BM25 PT
    print("\n[S4] Preparando BM25 PT...")
    tokenized_corpus = [tokenize_pt(t) for t in chunks_df["texto"].tolist()]
    bm25_pt = BM25Okapi(tokenized_corpus)
    print(f"[S4] BM25 PT preparado com {len(chunks_df)} chunks.")

    # Carregar modelo Qwen3
    print("\n[S4] Carregando modelo Qwen3...")
    gc.collect()
    tok_s4, mdl_s4 = load_qwen3(QWEN_MODEL)
    print(
        f"[S4] Modelo carregado: {QWEN_MODEL} | thinking: {ENABLE_THINKING} | device: {mdl_s4.device}"
    )

    # Processar questões
    print("\n[S4] Processando questões e gerando resultados...")
    latencias_s4 = []
    t0_total = time.perf_counter()
    rows_s4 = []

    for _, r in tqdm(
        gold_df.iterrows(), total=len(gold_df), desc="S4 - BM25_pt + Qwen3"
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
        retrieved = retrieve_bm25_pt(q, bm25_pt, top_k=TOP_K_S4)
        # print(f"retrieved: {retrieved}")
        retrieved_indices = [idx for _, idx in retrieved]
        ctxs = [chunks_df.iloc[i]["texto"] for i in retrieved_indices]
        # Generation
        answer = generate_s4_qwen3(q, ctxs, tok_s4, mdl_s4, debug=False)
        print(f"answer: {answer}")
        t1 = time.perf_counter()
        print(f"time: {t1 - t0}")
        latencias_s4.append(t1 - t0)

        rows_s4.append(
            {
                "question": q,
                "answer": answer,
                "contexts": ctxs,
                "ground_truth": gt,
                "reference_contexts": reference_contexts,
            }
        )

    t1_total = time.perf_counter()
    lat_media_s4 = float(np.mean(latencias_s4))
    throughput_s4 = len(gold_df) / (t1_total - t0_total)

    df_ragas_s4 = pd.DataFrame(rows_s4)
    df_ragas_s4.to_parquet(PROCESSED_DIR / "ragas_input_s4.parquet", index=False)

    # Metadados de performance
    metadata_s4 = {
        "scenario": "S4",
        "k_retrieval": TOP_K_S4,
        "max_new_tokens": MAX_NEW_TOKENS,
        "latency_mean_seconds": lat_media_s4,
        "throughput_qps": float(throughput_s4),
        "num_chunks": len(chunks_df),
        "num_questions": len(df_ragas_s4),
    }
    with open(RESULTS_DIR / "s4_runtime_metadata.json", "w") as f:
        json.dump(metadata_s4, f, indent=4)

    print(f"\n[S4] Salvo: {len(df_ragas_s4)} questões processadas")
    print(f"[S4] Latência média (s): {lat_media_s4:.4f}")
    print(f"[S4] Throughput (qps): {throughput_s4:.3f}")
    print(f"[S4] Resultados salvos em: {PROCESSED_DIR / 'ragas_input_s4.parquet'}")
    print(f"[S4] Metadados salvos em: {RESULTS_DIR / 's4_runtime_metadata.json'}")


if __name__ == "__main__":
    # test_routine()  # Descomente para rodar apenas 3 questões de teste
    main()  # Rotina principal para todo o goldset
