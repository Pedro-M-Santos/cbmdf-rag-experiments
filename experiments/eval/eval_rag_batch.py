#!/usr/bin/env python3
"""
Avaliação RAG usando RAGAS - VERSÃO OTIMIZADA PARA BATCH PROCESSING
Focado em apenas 2 métricas: answer_similarity e faithfulness

OTIMIZAÇÕES:
- Apenas 2 métricas (answer_similarity + faithfulness) para máxima velocidade
- Batch processing otimizado
- Suporte para Ollama (local, sem rate limits) e OpenAI

CONFIGURAÇÃO:
1. Para usar OpenAI:
   - Configure OPENAI_API_KEY no .env
   - export LLM_PROVIDER="openai"

2. Para usar Ollama (mais rápido, sem rate limits):
   - Instale: brew install ollama
   - Baixe modelo: ollama pull mistral
   - Inicie: ollama serve
   - export LLM_PROVIDER="ollama"

3. Variáveis de ambiente para tuning:
   - EVAL_BATCH_SIZE: tamanho do batch (padrão: 96)
   - EVAL_MAX_WORKERS_OPENAI: workers paralelos OpenAI (padrão: 16)
   - EVAL_MAX_WORKERS_OLLAMA: workers paralelos Ollama (padrão: 12)
   - EMBEDDING_BATCH_SIZE: batch size para embeddings (padrão: 256)

Exemplo:
  export EVAL_BATCH_SIZE=128 EVAL_MAX_WORKERS_OPENAI=20 python eval_rag_batch.py
"""

import os
import asyncio
import warnings
import time
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import ast
import json
import requests
from dotenv import load_dotenv
from datasets import Dataset
from ragas import aevaluate
from ragas.metrics import answer_similarity, faithfulness
from ragas.embeddings.huggingface_provider import HuggingFaceEmbeddings
from ragas.run_config import RunConfig

try:
    from ragas.llms import llm_factory
    from openai import OpenAI as OpenAIClient

    LLM_FACTORY_AVAILABLE = True
except ImportError:
    try:
        from ragas.llms import OpenAI

        LLM_FACTORY_AVAILABLE = False
    except ImportError:
        LLM_FACTORY_AVAILABLE = False
        OpenAI = None

# Carregar variáveis de ambiente
load_dotenv()

# ==== CONFIGURAÇÕES ====
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "openai").lower()
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "mistral")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

# Tuning de performance
EVAL_BATCH_SIZE = int(os.environ.get("EVAL_BATCH_SIZE", "96"))
EVAL_MAX_WORKERS_OPENAI = int(os.environ.get("EVAL_MAX_WORKERS_OPENAI", "16"))
EVAL_MAX_WORKERS_OLLAMA = int(os.environ.get("EVAL_MAX_WORKERS_OLLAMA", "12"))
EMBEDDING_BATCH_SIZE = int(os.environ.get("EMBEDDING_BATCH_SIZE", "256"))

# ==== PATHS ====
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from modules.config import BASE_DIR, PROCESSED_DIR
RESULTS_DIR = BASE_DIR / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"RESULTS_DIR: {RESULTS_DIR}")

# ==== DEVICE ====
device = "cuda" if torch.cuda.is_available() else "cpu"
if torch.backends.mps.is_available():
    device = "mps"
print(f"Device para embeddings: {device}")

# ==== EMBEDDINGS ====
emb_ragas = HuggingFaceEmbeddings(
    model="intfloat/multilingual-e5-small",
    use_api=False,
    device=device,
    normalize_embeddings=True,
    batch_size=EMBEDDING_BATCH_SIZE,
)
print(f"✓ Embeddings configurados (batch_size={EMBEDDING_BATCH_SIZE})")

# ==== LLM ====
evaluator_llm = None
use_ollama = False
openai_api_key = os.environ.get("OPENAI_API_KEY")

print(f"LLM_PROVIDER configurado: {LLM_PROVIDER}")

if LLM_PROVIDER == "ollama":
    print("Modo: Ollama (forçado)")
    try:
        response = requests.get(OLLAMA_BASE_URL.replace("/v1", "/api/tags"), timeout=2)
        if response.status_code == 200:
            if LLM_FACTORY_AVAILABLE:
                ollama_client = OpenAIClient(
                    api_key="ollama",
                    base_url=f"{OLLAMA_BASE_URL}/v1",
                )
                evaluator_llm = llm_factory(
                    OLLAMA_MODEL, provider="openai", client=ollama_client
                )
                use_ollama = True
                print(
                    f"✓ LLM configurado: Ollama {OLLAMA_MODEL} (local, sem rate limits)"
                )
            else:
                print("ERRO: Versão do RAGAS não suporta llm_factory")
        else:
            print(f"ERRO: Ollama não respondeu em {OLLAMA_BASE_URL}")
    except Exception as e:
        print(f"ERRO: Ollama não disponível: {e}")

elif LLM_PROVIDER == "openai":
    print("Modo: OpenAI (forçado)")
    if openai_api_key:
        try:
            if LLM_FACTORY_AVAILABLE:
                openai_client = OpenAIClient(api_key=openai_api_key)
                evaluator_llm = llm_factory("gpt-4o-mini", client=openai_client)
            elif OpenAI is not None:
                evaluator_llm = OpenAI(model="gpt-4o-mini", api_key=openai_api_key)
            if evaluator_llm:
                print("✓ LLM configurado: OpenAI gpt-4o-mini (cloud, com rate limits)")
        except Exception as e:
            print(f"ERRO ao configurar LLM: {e}")
    else:
        print("ERRO: OPENAI_API_KEY não encontrada")

else:  # auto
    print("Modo: Auto (detecção automática)")
    try:
        response = requests.get(OLLAMA_BASE_URL.replace("/v1", "/api/tags"), timeout=2)
        if response.status_code == 200 and LLM_FACTORY_AVAILABLE:
            ollama_client = OpenAIClient(
                api_key="ollama",
                base_url=f"{OLLAMA_BASE_URL}/v1",
            )
            evaluator_llm = llm_factory(
                OLLAMA_MODEL, provider="openai", client=ollama_client
            )
            use_ollama = True
            print(f"✓ LLM configurado: Ollama {OLLAMA_MODEL} (local)")
    except:
        pass

    if evaluator_llm is None and openai_api_key:
        try:
            if LLM_FACTORY_AVAILABLE:
                openai_client = OpenAIClient(api_key=openai_api_key)
                evaluator_llm = llm_factory("gpt-4o-mini", client=openai_client)
            elif OpenAI is not None:
                evaluator_llm = OpenAI(model="gpt-4o-mini", api_key=openai_api_key)
            if evaluator_llm:
                print("✓ LLM configurado: OpenAI gpt-4o-mini (fallback)")
        except Exception as e:
            print(f"ERRO ao configurar LLM: {e}")

if evaluator_llm is None:
    print("AVISO: LLM não configurado. faithfulness não funcionará.")

# ==== RunConfig ====
if use_ollama:
    run_cfg = RunConfig(
        timeout=300,
        max_retries=2,
        max_wait=20,
        max_workers=EVAL_MAX_WORKERS_OLLAMA,
    )
    print(f"✓ RunConfig Ollama: max_workers={EVAL_MAX_WORKERS_OLLAMA}")
else:
    run_cfg = RunConfig(
        timeout=600,
        max_retries=2,
        max_wait=30,
        max_workers=EVAL_MAX_WORKERS_OPENAI,
    )
    print(f"✓ RunConfig OpenAI: max_workers={EVAL_MAX_WORKERS_OPENAI}")

# ==== MÉTRICAS ====
# Apenas 2 métricas: answer_similarity (rápida) e faithfulness (requer LLM)
metrics = [answer_similarity, faithfulness]
print(f"✓ Métricas: {[m.name for m in metrics]}")


def safe_convert_to_list(x):
    """Converte valor para lista, tentando diferentes formatos."""
    if isinstance(x, np.ndarray):
        return x.tolist()
    elif isinstance(x, list):
        return x
    elif isinstance(x, str):
        try:
            parsed = json.loads(x)
            if isinstance(parsed, list):
                return parsed
        except:
            pass
        try:
            parsed = ast.literal_eval(x)
            if isinstance(parsed, list):
                return parsed
        except:
            pass
        return [x] if x else []
    elif x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    else:
        return [x] if x else []


async def eval_scenario(name: str):
    """
    Avalia um cenário usando apenas answer_similarity e faithfulness.

    Args:
        name: Nome do cenário (ex: "s6a")

    Returns:
        tuple: (result_df, summary_dict)
    """
    print(f"\n{'='*60}")
    print(f"AVALIANDO CENÁRIO {name.upper()}")
    print(f"{'='*60}")

    # Carregar dados
    input_file = PROCESSED_DIR / f"ragas_input_{name}.parquet"
    if not input_file.exists():
        print(f"ERRO: Arquivo não encontrado: {input_file}")
        return None, None

    df = pd.read_parquet(input_file)
    print(f"✓ Carregado {len(df)} questões de {input_file}")

    # Verificar colunas
    required_cols = ["question", "answer", "contexts", "ground_truth"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"ERRO: Colunas faltando: {missing_cols}")
        return None, None

    # Converter contexts para lista
    if df["contexts"].dtype == "object":
        df["contexts"] = df["contexts"].apply(safe_convert_to_list)

    # Processar reference_contexts se existir
    if "reference_contexts" in df.columns:
        if df["reference_contexts"].dtype == "object":
            df["reference_contexts"] = df["reference_contexts"].apply(
                safe_convert_to_list
            )
        print("✓ Coluna 'reference_contexts' encontrada")

    # Renomear colunas para formato RAGAS
    column_mapping = {
        "question": "user_input",
        "contexts": "retrieved_contexts",
        "answer": "response",
        "ground_truth": "reference",
    }
    df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})
    print(f"✓ Colunas renomeadas: {list(df.columns)}")

    # Converter para Dataset
    hf_ds = Dataset.from_pandas(df)

    # Executar avaliação
    print(f"\n🚀 Executando avaliação com batch processing...")
    print(f"   - Métricas: {[m.name for m in metrics]}")
    print(f"   - Batch size: {EVAL_BATCH_SIZE}")
    print(f"   - Max workers: {run_cfg.max_workers}")
    print(f"   - Timeout: {run_cfg.timeout}s")

    start_time = time.time()

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="aevaluate.*deprecated", category=DeprecationWarning
            )
            result = await aevaluate(
                dataset=hf_ds,
                metrics=metrics,
                embeddings=emb_ragas,
                llm=evaluator_llm,
                run_config=run_cfg,
                show_progress=True,
                batch_size=EVAL_BATCH_SIZE,
            )

        elapsed_time = time.time() - start_time
        print(
            f"\n⏱️  Tempo total: {elapsed_time:.1f}s ({elapsed_time/len(df):.2f}s por questão)"
        )

        # Salvar resultados
        result_df = result.to_pandas()
        output_file = RESULTS_DIR / f"{name}_metrics_batch.parquet"
        result_df.to_parquet(output_file, index=False)
        print(f"✓ Resultados salvos: {output_file}")

        # Summary
        summary = {
            "scenario": name.upper(),
            "time_seconds": elapsed_time,
            "time_per_question": elapsed_time / len(df),
            "num_questions": len(df),
        }
        numeric_cols = result_df.select_dtypes(include=["number"]).columns
        for col in numeric_cols:
            summary[f"{col}_mean"] = float(np.nanmean(result_df[col]))
            summary[f"{col}_std"] = float(np.nanstd(result_df[col]))

        summary_file = RESULTS_DIR / f"{name}_summary_batch.csv"
        pd.DataFrame([summary]).to_csv(summary_file, index=False)
        print(f"✓ Summary salvo: {summary_file}")

        print("\n📊 RESUMO:")
        print(f"  Tempo total: {summary['time_seconds']:.1f}s")
        print(f"  Tempo por questão: {summary['time_per_question']:.2f}s")
        for col in numeric_cols:
            mean_val = summary[f"{col}_mean"]
            std_val = summary[f"{col}_std"]
            print(f"  {col}: {mean_val:.4f} ± {std_val:.4f}")

        return result_df, summary

    except Exception as e:
        print(f"ERRO durante avaliação: {e}")
        import traceback

        traceback.print_exc()
        return None, None


async def main():
    """Função principal."""
    print("=" * 60)
    print("AVALIAÇÃO RAG - BATCH PROCESSING")
    print("Métricas: answer_similarity + faithfulness")
    print("=" * 60)

    if evaluator_llm is None:
        print("\n⚠️  AVISO: LLM não configurado!")
        print("   faithfulness requer LLM. Configure OPENAI_API_KEY ou use Ollama.")
        print("   Continuando apenas com answer_similarity...")

    # Avaliar cenário (ajuste o nome conforme necessário)
    scenario_name = os.environ.get("SCENARIO", "s6a")
    result_df, summary = await eval_scenario(scenario_name)

    if result_df is not None:
        print("\n" + "=" * 60)
        print("✅ AVALIAÇÃO CONCLUÍDA COM SUCESSO")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("❌ AVALIAÇÃO FALHOU")
        print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
