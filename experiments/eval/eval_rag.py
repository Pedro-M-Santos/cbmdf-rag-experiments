#!/usr/bin/env python3
"""
Avaliação RAG usando RAGAS
Avalia os resultados dos experimentos S1-S5 usando métricas RAGAS

OTIMIZAÇÕES IMPLEMENTADAS:
- Execução assíncrona habilitada (aevaluate) para paralelizar chamadas LLM
- Suporte para Ollama (modelo local, sem rate limits, mais rápido)
- Configurações otimizadas de runtime (timeouts, retries, workers)
- Detecção automática: Ollama > OpenAI (fallback)

CONFIGURAÇÃO:
1. Controle de LLM Provider (variável LLM_PROVIDER):
   - "auto" (padrão): Detecção automática (Ollama > OpenAI)
   - "ollama": Força uso de Ollama
   - "openai": Força uso de OpenAI
   - Exemplo: export LLM_PROVIDER="ollama"

2. Para usar Ollama:
   - Instale Ollama: https://ollama.com/download
   - Execute: ollama pull mistral (ou outro modelo)
   - Opcional: export OLLAMA_MODEL="llama3.2" (padrão: "mistral")
   - Opcional: export OLLAMA_BASE_URL="http://localhost:11434/v1"

3. Para usar OpenAI:
   - Configure OPENAI_API_KEY no .env
   - Se LLM_PROVIDER="auto", o script usa OpenAI se Ollama não estiver disponível

4. Para agilizar a avaliação (OpenAI):
   - EVAL_BATCH_SIZE: tamanho do batch no aevaluate (padrão 64; maior = menos overhead).
   - EVAL_MAX_WORKERS_OPENAI: workers paralelos para OpenAI (padrão 12; aumente com cuidado para rate limit).
   - EMBEDDING_BATCH_SIZE: batch size para embeddings (padrão 128; maior = mais rápido para métricas baseadas em embeddings).
   - Ex.: export EVAL_BATCH_SIZE=96 EVAL_MAX_WORKERS_OPENAI=16 EMBEDDING_BATCH_SIZE=256
   - Para máxima velocidade com LLM local: use LLM_PROVIDER=ollama (sem rate limit).
"""

import os
import asyncio
import warnings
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
from ragas.metrics import (
    context_precision,
    context_recall,
    answer_similarity,
    faithfulness,
)
from ragas.embeddings.huggingface_provider import HuggingFaceEmbeddings
from ragas.run_config import RunConfig

try:
    from ragas.llms import llm_factory
    from openai import OpenAI as OpenAIClient

    LLM_FACTORY_AVAILABLE = True
except ImportError:
    # Fallback para versões mais antigas do RAGAS
    try:
        from ragas.llms import OpenAI

        LLM_FACTORY_AVAILABLE = False
    except ImportError:
        LLM_FACTORY_AVAILABLE = False
        OpenAI = None

# Carregar variáveis de ambiente
load_dotenv()

# ==== CONTROLE DE LLM ====
# Variável para controlar qual LLM usar: "ollama", "openai" ou "auto" (detecção automática)
LLM_PROVIDER = os.environ.get(
    "LLM_PROVIDER", "openai"
).lower()  # padrão: auto (detecção automática)

# Configuração do modelo Ollama (pode ser sobrescrita via env var)
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "mistral")  # mistral é bom e eficiente
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

# Tuning de velocidade da avaliação (batch_size e workers para OpenAI)
EVAL_BATCH_SIZE = int(
    os.environ.get("EVAL_BATCH_SIZE", "64")
)  # maior = menos batches/overhead (aumentado de 48 para 64)
EVAL_MAX_WORKERS_OPENAI = int(
    os.environ.get("EVAL_MAX_WORKERS_OPENAI", "12")
)  # paralelismo OpenAI (aumentado de 8 para 12 - gpt-4o-mini suporta até ~10k RPM)

# ==== PATHS ====
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from modules.config import BASE_DIR, PROCESSED_DIR
RESULTS_DIR = BASE_DIR / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"BASE_DIR: {BASE_DIR}")
print(f"PROCESSED_DIR: {PROCESSED_DIR}")
print(f"RESULTS_DIR: {RESULTS_DIR}")

# ==== DEVICE: Detectar GPU/CPU ====
device = "cuda" if torch.cuda.is_available() else "cpu"
if torch.backends.mps.is_available():
    device = "mps"  # Apple Silicon
print(f"Device para embeddings: {device}")

# ==== EMBEDDINGS ====
# Batch size maior para embeddings acelera processamento de métricas baseadas em embeddings
EMBEDDING_BATCH_SIZE = int(os.environ.get("EMBEDDING_BATCH_SIZE", "128"))
emb_ragas = HuggingFaceEmbeddings(
    model="intfloat/multilingual-e5-small",
    use_api=False,
    device=device,
    normalize_embeddings=True,
    batch_size=EMBEDDING_BATCH_SIZE,  # Aumentado para acelerar processamento
)

# ==== LLM para métricas que requerem LLM (ex: faithfulness) ====
evaluator_llm = None
use_ollama = False

ollama_base_url = os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL)
ollama_model = os.environ.get("OLLAMA_MODEL", OLLAMA_MODEL)
openai_api_key = os.environ.get("OPENAI_API_KEY")

print(f"LLM_PROVIDER configurado: {LLM_PROVIDER}")

# Configurar LLM baseado na variável de controle
if LLM_PROVIDER == "ollama":
    # Forçar uso de Ollama
    print("Modo: Ollama (forçado)")
    try:
        # Testar conexão com Ollama
        response = requests.get(ollama_base_url.replace("/v1", "/api/tags"), timeout=2)
        if response.status_code == 200:
            if LLM_FACTORY_AVAILABLE:
                # Criar cliente OpenAI-compatible para Ollama
                ollama_client = OpenAIClient(
                    api_key="ollama",  # Ollama não precisa de key real
                    base_url=ollama_base_url,
                )
                evaluator_llm = llm_factory(
                    ollama_model, provider="openai", client=ollama_client
                )
                use_ollama = True
                print(
                    f"✓ LLM configurado: Ollama {ollama_model} (local, sem rate limits)"
                )
            else:
                print(
                    "AVISO: Versão do RAGAS não suporta llm_factory. Use versão mais recente."
                )
        else:
            print(f"ERRO: Ollama não respondeu corretamente em {ollama_base_url}")
    except Exception as e:
        print(f"ERRO: Ollama não disponível em {ollama_base_url}: {e}")
        print("Configure Ollama ou mude LLM_PROVIDER para 'openai' ou 'auto'")

elif LLM_PROVIDER == "openai":
    # Forçar uso de OpenAI
    print("Modo: OpenAI (forçado)")
    if openai_api_key:
        try:
            if LLM_FACTORY_AVAILABLE:
                # Versão mais recente do RAGAS com llm_factory
                openai_client = OpenAIClient(api_key=openai_api_key)
                evaluator_llm = llm_factory("gpt-4o-mini", client=openai_client)
            elif OpenAI is not None:
                # Versão mais antiga do RAGAS
                evaluator_llm = OpenAI(model="gpt-4o-mini", api_key=openai_api_key)
            else:
                evaluator_llm = None
                print("AVISO: Não foi possível importar LLM do RAGAS")
            if evaluator_llm:
                print("✓ LLM configurado: OpenAI gpt-4o-mini (cloud, com rate limits)")
        except Exception as e:
            print(f"AVISO: Erro ao configurar LLM: {e}")
            evaluator_llm = None
    else:
        print(
            "ERRO: OPENAI_API_KEY não encontrada. Configure a chave ou mude LLM_PROVIDER para 'ollama' ou 'auto'"
        )

else:
    # Modo "auto": detecção automática (Ollama > OpenAI)
    print("Modo: Auto (detecção automática)")
    # Tentar usar Ollama primeiro (mais rápido e sem rate limits)
    try:
        # Testar conexão com Ollama
        response = requests.get(ollama_base_url.replace("/v1", "/api/tags"), timeout=2)
        if response.status_code == 200:
            if LLM_FACTORY_AVAILABLE:
                # Criar cliente OpenAI-compatible para Ollama
                ollama_client = OpenAIClient(
                    api_key="ollama",  # Ollama não precisa de key real
                    base_url=ollama_base_url,
                )
                evaluator_llm = llm_factory(
                    ollama_model, provider="openai", client=ollama_client
                )
                use_ollama = True
                print(
                    f"✓ LLM configurado: Ollama {ollama_model} (local, sem rate limits)"
                )
            else:
                print(
                    "AVISO: Versão do RAGAS não suporta llm_factory. Use versão mais recente."
                )
    except Exception as e:
        print(f"Ollama não disponível em {ollama_base_url}: {e}")
        print("Tentando usar OpenAI como fallback...")

    # Fallback para OpenAI se Ollama não estiver disponível
    if evaluator_llm is None:
        if openai_api_key:
            try:
                if LLM_FACTORY_AVAILABLE:
                    # Versão mais recente do RAGAS com llm_factory
                    openai_client = OpenAIClient(api_key=openai_api_key)
                    evaluator_llm = llm_factory("gpt-4o-mini", client=openai_client)
                elif OpenAI is not None:
                    # Versão mais antiga do RAGAS
                    evaluator_llm = OpenAI(model="gpt-4o-mini", api_key=openai_api_key)
                else:
                    evaluator_llm = None
                    print("AVISO: Não foi possível importar LLM do RAGAS")
                if evaluator_llm:
                    print(
                        "✓ LLM configurado: OpenAI gpt-4o-mini (cloud, com rate limits)"
                    )
            except Exception as e:
                print(f"AVISO: Erro ao configurar LLM: {e}")
                evaluator_llm = None
        else:
            print(
                "AVISO: Nem Ollama nem OPENAI_API_KEY encontrados. Métricas que requerem LLM não estarão disponíveis."
            )

# ==== RunConfig: mais workers quando NÃO tiver LLM ====
run_cfg_no_llm = RunConfig(
    timeout=3600,
    max_workers=16,  # pode paralelizar bem S1–S4 (só embeddings)
)

# RunConfig para Ollama (sem rate limits, pode usar mais workers)
run_cfg_with_ollama = RunConfig(
    timeout=300,  # timeout menor pois é local
    max_retries=2,  # menos retries pois é mais estável localmente
    max_workers=8,  # mais workers pois não tem rate limit
)

# RunConfig para OpenAI (workers configurável via EVAL_MAX_WORKERS_OPENAI)
# Timeout reduzido para detectar problemas mais rápido; retries reduzidos para evitar esperas
run_cfg_with_openai = RunConfig(
    timeout=600,  # 10 min por operação (reduzido de 3600s)
    max_retries=2,  # reduzido de 3 para evitar esperas desnecessárias
    max_wait=30,  # máximo 30s entre retries (reduzido de 60s)
    max_workers=EVAL_MAX_WORKERS_OPENAI,
)


async def eval_scenario(name: str, metrics, use_llm: bool = False):
    """
    Avalia um cenário usando RAGAS.

    Args:
        name: Nome do cenário ("s1", "s2", "s3", "s4", "s5")
        metrics: Lista de métricas ragas (ex: [context_precision, context_recall, answer_similarity])
        use_llm: Se True, usa o GPT como LLM-judge (necessário p/ faithfulness/S5)

    Returns:
        tuple: (result_df, summary_dict)
    """
    print(f"\n=== Avaliando cenário {name.upper()} ===")

    # 1) Carregar input do RAGAS gerado no run_rag
    input_file = PROCESSED_DIR / f"ragas_input_{name}.parquet"
    if not input_file.exists():
        print(f"ERRO: Arquivo não encontrado: {input_file}")
        return None, None

    df = pd.read_parquet(input_file)
    print(f"Carregado {len(df)} questões de {input_file}")

    # Verificar colunas necessárias
    required_cols = ["question", "answer", "contexts", "ground_truth"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"ERRO: Colunas faltando: {missing_cols}")
        return None, None

    # Função auxiliar para converter valores para lista
    # Parquet pode salvar listas como strings ou outros formatos
    def safe_convert_to_list(x):
        """Converte valor para lista, tentando diferentes formatos."""
        # Lidar com numpy arrays primeiro
        if isinstance(x, np.ndarray):
            return x.tolist()
        elif isinstance(x, list):
            return x
        elif isinstance(x, str):
            # Tentar JSON primeiro
            try:
                parsed = json.loads(x)
                if isinstance(parsed, list):
                    return parsed
            except:
                pass
            # Tentar ast.literal_eval
            try:
                parsed = ast.literal_eval(x)
                if isinstance(parsed, list):
                    return parsed
            except:
                pass
            # Se for string não-JSON, retornar como lista com um elemento
            return [x] if x else []
        elif x is None or (isinstance(x, float) and np.isnan(x)):
            return []
        else:
            return [x] if x else []

    # Converter contexts para lista se necessário
    if df["contexts"].dtype == "object":
        df["contexts"] = df["contexts"].apply(safe_convert_to_list)

    # Processar reference_contexts se existir (necessário para context_precision e context_recall)
    if "reference_contexts" in df.columns:
        if df["reference_contexts"].dtype == "object":
            df["reference_contexts"] = df["reference_contexts"].apply(
                safe_convert_to_list
            )
        print(f"Coluna 'reference_contexts' encontrada e processada")
    else:
        print(
            f"AVISO: Coluna 'reference_contexts' não encontrada. context_precision e context_recall podem não funcionar corretamente."
        )

    # Renomear colunas para o formato esperado pelo RAGAS
    # RAGAS espera: user_input, retrieved_contexts, response, reference, reference_contexts
    column_mapping = {
        "question": "user_input",
        "contexts": "retrieved_contexts",
        "answer": "response",
        "ground_truth": "reference",
    }
    # Apenas renomear colunas que existem no DataFrame
    df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})
    print(f"Colunas renomeadas para formato RAGAS: {list(df.columns)}")

    hf_ds = Dataset.from_pandas(df)

    # 2) Escolher RunConfig e LLM
    if use_llm:
        if evaluator_llm is None:
            print("ERRO: LLM não configurado, mas use_llm=True. Pulando avaliação.")
            return None, None
        # Usar configuração otimizada baseada no tipo de LLM
        if use_ollama:
            run_cfg = run_cfg_with_ollama
            print(
                "Usando RunConfig otimizado para Ollama (mais workers, sem rate limits)"
            )
        else:
            run_cfg = run_cfg_with_openai
            print("Usando RunConfig conservador para OpenAI (rate limits)")
        llm_to_use = evaluator_llm
    else:
        run_cfg = run_cfg_no_llm
        llm_to_use = None

    # 3) Rodar o RAGAS com execução assíncrona para melhor performance
    import time

    print(f"Executando avaliação com {len(metrics)} métricas...")
    print(f"✓ batch_size={EVAL_BATCH_SIZE}, max_workers={run_cfg.max_workers}")
    print(f"✓ timeout={run_cfg.timeout}s, max_retries={run_cfg.max_retries}")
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
                llm=llm_to_use,
                run_config=run_cfg,
                show_progress=True,
                batch_size=EVAL_BATCH_SIZE,
            )
        elapsed_time = time.time() - start_time
        print(
            f"\n⏱️  Tempo total: {elapsed_time:.1f}s ({elapsed_time/len(df):.2f}s por questão)"
        )

        result_df = result.to_pandas()
        output_file = RESULTS_DIR / f"{name}_metrics_per_question.parquet"
        result_df.to_parquet(output_file, index=False)
        print(f"Resultados salvos em: {output_file}")

        # 4) Summary: só colunas numéricas
        summary = {"scenario": name.upper()}
        numeric_cols = result_df.select_dtypes(include=["number"]).columns
        for col in numeric_cols:
            summary[f"{col}_mean"] = float(np.nanmean(result_df[col]))

        summary_file = RESULTS_DIR / f"{name}_summary.csv"
        pd.DataFrame([summary]).to_csv(summary_file, index=False)
        print(f"Summary salvo em: {summary_file}")

        print("\nSummary:")
        for key, value in summary.items():
            print(f"  {key}: {value}")

        return result_df, summary

    except Exception as e:
        print(f"ERRO durante avaliação: {e}")
        import traceback

        traceback.print_exc()
        return None, None


async def main():
    """Função principal para avaliar todos os cenários."""
    print("=" * 60)
    print("AVALIAÇÃO RAG - RAGAS")
    print("=" * 60)

    # Métricas básicas (não requerem LLM)
    metrics_basic = [context_precision, context_recall, answer_similarity]

    # Métricas com LLM
    # Nota: Se precisar acelerar ainda mais, comente métricas menos críticas
    # answer_similarity é rápida (só embeddings), faithfulness é mais lenta (requer LLM)
    metrics_with_llm = [
        context_precision,  # requer LLM para alguns casos
        context_recall,  # requer LLM para alguns casos
        answer_similarity,  # rápida (só embeddings)
        faithfulness,  # mais lenta (múltiplas chamadas LLM por questão)
    ]

    # Avaliar S1, S2, S3 (sem LLM)
    # print("\n" + "=" * 60)
    # print("AVALIANDO CENÁRIOS SEM LLM (S1, S2, S3)")
    # print("=" * 60)

    # result_df_s1, summary_s1 = await eval_scenario("s1", metrics_basic, use_llm=False)
    # result_df_s2, summary_s2 = await eval_scenario("s2", metrics_basic, use_llm=False)
    # result_df_s3, summary_s3 = await eval_scenario("s3", metrics_basic, use_llm=False)

    # Avaliar S4, S5 (com LLM)
    if evaluator_llm is not None:
        print("\n" + "=" * 60)
        print("AVALIANDO CENÁRIOS COM LLM (S5)")
        print("=" * 60)

        # result_df_s4, summary_s4 = await eval_scenario(
        #     "s4", metrics_with_llm, use_llm=True
        # )
        # result_df_s5, summary_s5 = await eval_scenario(
        #     "s5", metrics_with_llm, use_llm=True
        # )
        # result_df_s6, summary_s6 = await eval_scenario(
        #     "s6", metrics_with_llm, use_llm=True
        # )
        result_df_s6a, summary_s6a = await eval_scenario(
            "s6a", metrics_with_llm, use_llm=True
        )
        # result_df_s7, summary_s7 = await eval_scenario(
        #     "s7", metrics_with_llm, use_llm=True
        # )
    else:
        print("\n" + "=" * 60)
        print("PULANDO CENÁRIOS COM LLM (S4, S5) - OPENAI_API_KEY não configurada")
        print("=" * 60)

    print("\n" + "=" * 60)
    print("AVALIAÇÃO CONCLUÍDA")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
