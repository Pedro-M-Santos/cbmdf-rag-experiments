# RAG Experiments — CBMDF Normative Retrieval

Avaliação de arquiteturas RAG aplicadas ao corpus normativo do CBMDF (leis, portarias, instruções normativas, normas técnicas, etc.).

O design experimental varia **um componente por vez**, permitindo comparação rigorosa entre os cenários.

---

## Experimentos

### Bloco 1 — Recuperação (geração extrativa)

| Cenário | Recuperação  | Geração   |
| ------- | ------------ | --------- |
| **S1**  | BM25         | extrativa |
| **S2**  | FAISS        | extrativa |
| **S3**  | BM25 + FAISS | extrativa |

### Bloco 2 — Modelo de Geração

| Cenário  | Recuperação | Geração                              |
| -------- | ----------- | ------------------------------------ |
| **S4**   | BM25        | Qwen3-0.6B (transformers, CPU)       |
| **S5**   | BM25        | ChatGPT 4.1 (API OpenAI)             |
| **S6**   | BM25        | Qwen3-0.6B via llama.cpp (GGUF Q4)   |
| **S6a**  | BM25        | Qwen3-0.6B via llama.cpp (GGUF Q8)   |
| **S7**   | BM25        | Qwen3-1.7B via llama.cpp (GGUF Q4)   |
| **S7a**  | BM25        | Qwen3-1.7B via llama.cpp (GGUF Q8)   |

---

## Estrutura

```
legis/
├── modules/          # Utilitários compartilhados (config, chunking, embedding, FAISS, goldset)
├── experiments/
│   ├── run/          # Scripts de execução (run_rag_s1.py … run_rag_s7a.py)
│   └── eval/         # Scripts de avaliação RAGAS (eval_rag*.py)
├── notebooks/        # Análises e visualizações
├── data/
│   ├── catalogo_raw.json   # Catálogo de documentos
│   └── goldset/            # Conjunto de avaliação (perguntas + respostas de referência)
└── .env.example      # Variáveis de ambiente necessárias
```

---

## Configuração

```bash
cp .env.example .env   # preencha OPENAI_API_KEY se for usar S5
pip install -r requirements.txt
```

O `BASE_DIR` é detectado automaticamente a partir do diretório raiz do repositório. Para sobrescrever:

```bash
export LEGIS_BASE_DIR="/caminho/para/legis"
```

---

## Métricas coletadas

Cada experimento gera (via RAGAS):

- `context_precision`, `context_recall`, `answer_similarity`, `faithfulness`
- latência média por query, throughput (qps), uso de memória do índice

---

## Chunking

Todos os cenários usam **chunking fixo**: 512 tokens, overlap de 64 tokens, encoding `cl100k_base`.

---

## Ambiente de execução

MacBook Pro M3 Pro — 18 GB RAM — CPU (sem GPU).
