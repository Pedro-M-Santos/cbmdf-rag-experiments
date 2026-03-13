# ============================================================================
# CATALOG_UTILS.PY - Funções de catálogo
# ============================================================================
from typing import Optional, Dict, List
from datetime import datetime
import re
import json
import pandas as pd
from pathlib import Path
from modules.config import PROCESSED_DIR, RAW_DIR, CATALOGO_JSON, CATALOGO_PARQUET, TIPO_PASTA


def ensure_dirs() -> None:
    """Garante que pastas processed/ e resultados/ existam."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _build_catalog_from_json(json_path: Path) -> pd.DataFrame:
    """Constrói um DataFrame de catálogo a partir do catalogo_raw.json."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    arquivos = data["arquivos"]
    df = pd.DataFrame(arquivos)
    if df.empty:
        df = pd.DataFrame(
            columns=["arquivo", "tipo", "numero", "ano", "tamanho_bytes", "tamanho_mb"]
        )
        df["caminho_pdf"] = pd.Series(dtype=str)
        return df

    def montar_caminho(row):
        tipo = row["tipo"]
        nome_arquivo = row["arquivo"]
        pasta = TIPO_PASTA.get(tipo)
        if pasta is None:
            return RAW_DIR / "documents" / nome_arquivo
        return RAW_DIR / "documents" / pasta / nome_arquivo

    df["caminho_pdf"] = df.apply(montar_caminho, axis=1)
    df["caminho_pdf"] = df["caminho_pdf"].astype(str)
    return df


def load_catalog(force_from_json: bool = False) -> pd.DataFrame:
    """Carrega o catálogo de normas."""
    ensure_dirs()
    if CATALOGO_PARQUET.exists() and not force_from_json:
        return pd.read_parquet(CATALOGO_PARQUET)
    if not CATALOGO_JSON.exists():
        raise FileNotFoundError(
            f"Arquivo de catálogo JSON não encontrado: {CATALOGO_JSON}"
        )
    df = _build_catalog_from_json(CATALOGO_JSON)
    df.to_parquet(CATALOGO_PARQUET, index=False)
    return df


def detect_new_pdfs(
    catalogo_atual: pd.DataFrame, catalogo_antigo: Optional[pd.DataFrame]
) -> pd.DataFrame:
    """Dado um catálogo atual e um catálogo antigo, retorna apenas os PDFs novos."""
    if catalogo_antigo is None or catalogo_antigo.empty:
        return catalogo_atual.copy()
    antigos = set(catalogo_antigo["arquivo"])
    novos = catalogo_atual[~catalogo_atual["arquivo"].isin(antigos)].copy()
    return novos


def _parse_filename(filename: str) -> Dict[str, str]:
    """Extrai tipo, número e ano do nome do arquivo."""
    name = filename.replace(".pdf", "")
    tipos = sorted(TIPO_PASTA.keys(), key=len, reverse=True)
    tipo = None
    for t in tipos:
        if name.startswith(t + "_") or name == t:
            tipo = t
            break
    if not tipo:
        parts = name.split("_", 1)
        if len(parts) > 0:
            tipo = parts[0]
    if tipo and name.startswith(tipo + "_"):
        rest = name[len(tipo) + 1 :]
    elif tipo and name == tipo:
        rest = ""
    else:
        rest = name
    numero = "N/A"
    ano = "N/A"
    if rest:
        parts = rest.split("_")
        for i, part in enumerate(parts):
            if re.match(r"^\d{4}$", part):
                year_val = int(part)
                if 1900 <= year_val <= 2100:
                    ano = part
                    if i > 0:
                        numero = parts[i - 1]
                    break
        if ano == "N/A" and len(parts) > 0:
            if re.match(r"^\d+$", parts[0]):
                numero = parts[0]
    return {"tipo": tipo or "UNKNOWN", "numero": numero, "ano": ano}


def generate_catalog() -> None:
    """Gera o arquivo catalogo_raw.json varrendo todos os PDFs nas pastas definidas."""
    print(f"[INFO] Iniciando geração de catálogo...")
    print(f"[INFO] RAW_DIR: {RAW_DIR}")
    print(f"[INFO] RAW_DIR existe: {RAW_DIR.exists()}")
    arquivos: List[Dict[str, str]] = []
    arquivos_processados: set = set()
    pastas_unicas: Dict[Optional[str], List[str]] = {}
    for tipo, pasta in TIPO_PASTA.items():
        if pasta not in pastas_unicas:
            pastas_unicas[pasta] = []
        pastas_unicas[pasta].append(tipo)
    for pasta, tipos_na_pasta in pastas_unicas.items():
        if pasta is None:
            dir_path = RAW_DIR / "documents"
        else:
            dir_path = RAW_DIR / "documents" / pasta
        if not dir_path.exists():
            print(f"[INFO] Pasta não encontrada: {dir_path}")
            continue
        pdfs_encontrados = list(dir_path.glob("*.pdf"))
        if pdfs_encontrados:
            print(f"[INFO] Encontrados {len(pdfs_encontrados)} PDFs em: {dir_path}")
        for pdf_file in dir_path.glob("*.pdf"):
            if pdf_file.name in arquivos_processados:
                continue
            arquivos_processados.add(pdf_file.name)
            meta = _parse_filename(pdf_file.name)
            if meta["tipo"] not in TIPO_PASTA:
                for tipo_candidato in tipos_na_pasta:
                    if pdf_file.name.startswith(
                        tipo_candidato + "_"
                    ) or pdf_file.name.startswith(tipo_candidato):
                        meta["tipo"] = tipo_candidato
                        break
                if meta["tipo"] not in TIPO_PASTA:
                    meta["tipo"] = tipos_na_pasta[0] if tipos_na_pasta else "UNKNOWN"
            tamanho_bytes = pdf_file.stat().st_size
            tamanho_mb = round(tamanho_bytes / (1024 * 1024), 2)
            arquivos.append(
                {
                    "arquivo": pdf_file.name,
                    "tipo": meta["tipo"],
                    "numero": meta["numero"],
                    "ano": meta["ano"],
                    "tamanho_bytes": str(tamanho_bytes),
                    "tamanho_mb": str(tamanho_mb),
                }
            )
    total_arquivos = len(arquivos)
    total_mb = sum(float(a["tamanho_mb"]) for a in arquivos)
    por_tipo: Dict[str, int] = {}
    por_ano: Dict[str, int] = {}
    for arquivo in arquivos:
        tipo = arquivo["tipo"]
        ano = arquivo["ano"]
        por_tipo[tipo] = por_tipo.get(tipo, 0) + 1
        if ano != "N/A":
            por_ano[ano] = por_ano.get(ano, 0) + 1
    catalogo = {
        "gerado_em": datetime.now().isoformat(),
        "total_arquivos": total_arquivos,
        "total_mb": total_mb,
        "por_tipo": por_tipo,
        "por_ano": por_ano,
        "arquivos": arquivos,
    }
    CATALOGO_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(CATALOGO_JSON, "w", encoding="utf-8") as f:
        json.dump(catalogo, f, ensure_ascii=False, indent=2)
    print(f"Catálogo gerado: {total_arquivos} arquivos encontrados")
    print(f"Salvo em: {CATALOGO_JSON}")
