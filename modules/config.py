# ============================================================================
# CONFIG.PY - Configuração de paths
# ============================================================================
from pathlib import Path
import os


def get_base_dir() -> Path:
    # Primeiro, verifica se há variável de ambiente definida
    if "LEGIS_BASE_DIR" in os.environ:
        base = os.environ["LEGIS_BASE_DIR"]
        print(f"Base directory (from env): {base}")
        return Path(base)

    # Se não estiver no Colab, tenta detectar o caminho local automaticamente
    # Procura pelo diretório atual ou pai que contenha a pasta 'modules'
    current_file = Path(__file__).resolve()
    # Se config.py está em modules/, o BASE_DIR é o diretório pai
    if current_file.parent.name == "modules":
        potential_base = current_file.parent.parent
        if (potential_base / "modules" / "config.py").exists():
            base = str(potential_base)
            print(f"Base directory (auto-detected): {base}")
            return Path(base)

    # Fallback: caminho do Colab (para compatibilidade)
    base = "/content/drive/MyDrive/legis"
    print(f"Base directory (default/Colab): {base}")
    return Path(base)


BASE_DIR = get_base_dir()
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = DATA_DIR / "resultados"
GOLDSET_DIR = DATA_DIR / "goldset"

# Arquivos principais
CATALOGO_JSON = DATA_DIR / "catalogo_raw.json"
CATALOGO_PARQUET = PROCESSED_DIR / "catalogo.parquet"

# >>> nomes alinhados com o notebook de RAG
CHUNKS_FIXED_PARQUET = PROCESSED_DIR / "chunks_fixed.parquet"
CHUNKS_STRUCTURED_PARQUET = PROCESSED_DIR / "chunks_structured.parquet"

EMBEDDINGS_NPY = PROCESSED_DIR / "embeddings.npy"
FAISS_INDEX_FILE = PROCESSED_DIR / "faiss.index"
METADATA_JSON = PROCESSED_DIR / "metadata.json"

TIPO_PASTA = {
    "BITP": "boletim-tecnico-profissional",
    "IN": "instrucao-normativa",
    "LF": "lei",
    "LD": "lei",
    "DECD": "lei",
    "DECF": "lei",
    "MAN": "manual",
    "NEO": "norma-emprego",
    "NT": "norma-tecnica",
    "POP": "pop",
    "POR": "portaria",
    "INSGER": None,
    "PLANES": None,
    "RUBM": None,
}
