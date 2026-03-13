# ============================================================================
# CHUNKING_UTILS.PY - Funções de chunking
# ============================================================================
from __future__ import annotations
from typing import Any, Optional, List, Dict

try:
    import tiktoken
except ImportError:
    tiktoken = None

from pypdf import PdfReader
from pypdf.errors import PdfReadError
from pathlib import Path
from modules.config import BASE_DIR
import json
import re
import pandas as pd


def pdf_to_text(pdf_path: Path, max_pages: Optional[int] = 60) -> str:
    """Extrai texto de um PDF de forma tolerante a erros."""
    try:
        reader = PdfReader(str(pdf_path))
    except PdfReadError as e:
        print(f"[ERRO] PdfReadError em {pdf_path.name}: {e}")
        return ""
    except Exception as e:
        print(f"[ERRO] Não consegui abrir {pdf_path.name}: {e}")
        return ""
    partes: List[str] = []
    for i, page in enumerate(reader.pages):
        if max_pages is not None and i >= max_pages:
            break
        try:
            text = page.extract_text() or ""
        except Exception as e:
            print(f"[ERRO] Página {i} de {pdf_path.name}: {e}")
            text = ""
        partes.append(text)
    return "\n".join(partes)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens in text using tiktoken."""
    if tiktoken is None:
        raise ImportError(
            "tiktoken is required for token counting. Install it with: pip install tiktoken"
        )
    encoding = tiktoken.get_encoding(encoding_name)
    return len(encoding.encode(text))


def fixed_chunking(
    text: str, size_tokens: int = 512, overlap_tokens: int = 64
) -> List[str]:
    """Split text into fixed-size chunks with overlap."""
    if tiktoken is None:
        raise ImportError(
            "tiktoken is required for fixed chunking. Install it with: pip install tiktoken"
        )
    encoding = tiktoken.get_encoding("cl100k_base")
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current_chunk: List[str] = []
    current_tokens = 0
    for sentence in sentences:
        sent_tokens = len(encoding.encode(sentence))
        if current_tokens + sent_tokens > size_tokens and current_chunk:
            chunks.append(" ".join(current_chunk))
            overlap_text = " ".join(current_chunk)
            overlap_sentences = re.split(r"(?<=[.!?])\s+", overlap_text)
            overlap_tokens_count = 0
            overlap_chunk: List[str] = []
            for sent in reversed(overlap_sentences):
                sent_toks = len(encoding.encode(sent))
                if overlap_tokens_count + sent_toks <= overlap_tokens:
                    overlap_chunk.insert(0, sent)
                    overlap_tokens_count += sent_toks
                else:
                    break
            current_chunk = overlap_chunk
            current_tokens = overlap_tokens_count
        current_chunk.append(sentence)
        current_tokens += sent_tokens
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def chunk(
    text: str,
    document_id: Optional[str] = None,
    doc_id: Optional[str] = None,
    size_tokens: int = 512,
    overlap_tokens: int = 64,
    cache_dir: Optional[Path] = None,
    cache_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Main chunking function that supports fixed chunking."""
    doc_id = doc_id or document_id
    if cache_dir is not None and cache_key is not None:
        cache_file = Path(cache_dir) / f"{cache_key}.jsonl"
        if cache_file.exists():
            chunks = []
            with open(cache_file, "r", encoding="utf-8") as f:
                for line in f:
                    chunks.append(json.loads(line))
            return chunks

    chunk_texts = fixed_chunking(text, size_tokens, overlap_tokens)
    chunks = [
        {
            "text": chunk_text,
            "metadata": {
                "mode": "fixed",
                "size_tokens": size_tokens,
                "overlap_tokens": overlap_tokens,
            },
        }
        for chunk_text in chunk_texts
    ]
    if doc_id:
        for i, chunk_dict in enumerate(chunks):
            chunk_dict["doc_id"] = doc_id
            chunk_dict["chunk_id"] = f"{doc_id}_chunk_{i:04d}"

    if cache_dir is not None and cache_key is not None:
        cache_file = Path(cache_dir) / f"{cache_key}.jsonl"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            for chunk_dict in chunks:
                f.write(json.dumps(chunk_dict, ensure_ascii=False) + "\n")
    return chunks


def build_chunks_for_catalog(
    catalog_df: pd.DataFrame,
    size_tokens: int = 512,
    overlap_tokens: int = 64,
    max_pages: Optional[int] = 60,
    cache_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Gera um DataFrame de chunks para todos os PDFs listados em catalog_df."""
    from tqdm import tqdm

    registros: List[Dict[str, Any]] = []
    for _, row in tqdm(catalog_df.iterrows(), total=len(catalog_df)):
        caminho_str = row["caminho_pdf"]
        pdf_path = (
            Path(caminho_str) if not isinstance(caminho_str, Path) else caminho_str
        )
        if not pdf_path.exists():
            print(f"[WARN] PDF não encontrado: {pdf_path}")
            continue
        doc_id = row["arquivo"]
        texto = pdf_to_text(pdf_path, max_pages=max_pages)
        if not texto.strip():
            print(f"[WARN] Sem texto extraído: {pdf_path.name}")
            continue
        chunk_dicts = chunk(
            texto,
            document_id=doc_id,
            doc_id=doc_id,
            size_tokens=size_tokens,
            overlap_tokens=overlap_tokens,
            cache_dir=cache_dir,
            cache_key=doc_id,
        )
        for ch in chunk_dicts:
            meta = ch.get("metadata", {}) or {}
            registros.append(
                {
                    "arquivo": row["arquivo"],
                    "tipo": row["tipo"],
                    "numero": row["numero"],
                    "ano": row["ano"],
                    "doc_id": ch.get("doc_id", doc_id),
                    "chunk_id": ch.get("chunk_id", None),
                    "mode": meta.get("mode", "fixed"),
                    "texto": ch["text"],
                    "metadata_json": json.dumps(meta, ensure_ascii=False),
                }
            )
    return pd.DataFrame(registros)


# Teste com um arquivo de teste
if __name__ == "__main__":
    pdf_path = (
        BASE_DIR
        / "data"
        / "raw"
        / "documents"
        / "lei"
        / "DECD_15625_1994_QUADRO-OFICIAIS-BM-SAUDE.pdf"
    )
    text = pdf_to_text(pdf_path)
    print(text)
    chunks = chunk(text)
    print(chunks)
