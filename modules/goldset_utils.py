# goldset_utils.py
from pathlib import Path
from typing import Optional, Tuple

import json
import pandas as pd

from modules.config import GOLDSET_DIR, TIPO_PASTA

GOLDSET_FILE = GOLDSET_DIR / "goldset.json"


def load_goldset(
    file_name: str,
    base_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Carrega um goldset em formato JSON (lista de registros) e retorna DataFrame.

    - file_name: nome do arquivo, ex: "goldset_v2.json"
    - base_dir: por padrão, usa GOLDSET_DIR
    """
    if base_dir is None:
        base_dir = GOLDSET_DIR

    path = base_dir / file_name
    if not path.exists():
        raise FileNotFoundError(f"Goldset não encontrado: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    df = pd.DataFrame(data)
    return df


def analyze_goldset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Analisa o goldset e retorna DataFrames com contagens de complexidade e tipo.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (df_complexity, df_type)
    """
    complexity_count = {
        "fácil": 0,
        "médio": 0,
        "difícil": 0,
    }

    type_count = {tipo: 0 for tipo in TIPO_PASTA.keys()}

    with open(GOLDSET_FILE, "r", encoding="utf-8") as f:
        goldset_data = json.load(f)
        df = pd.DataFrame(
            goldset_data, columns=["id", "question", "ground_truth", "metadata"]
        ).set_index("id")
        for i, row in df.iterrows():
            if row["metadata"]["complexity"] == "fácil":
                complexity_count["fácil"] += 1
            elif row["metadata"]["complexity"] == "médio":
                complexity_count["médio"] += 1
            elif row["metadata"]["complexity"] == "difícil":
                complexity_count["difícil"] += 1
            else:
                print(f"Complexity not found: {row['metadata']['complexity']}")

            # Type Analysis
            source = str(row["metadata"]["source"])
            for tipo in TIPO_PASTA.keys():
                if source.startswith(tipo):
                    type_count[tipo] += 1

    df_type = pd.DataFrame.from_dict(type_count, orient="index", columns=["count"])

    df_complexity = pd.DataFrame.from_dict(
        complexity_count, orient="index", columns=["count"]
    )
    return df_complexity, df_type


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    df_complexity, df_type = analyze_goldset()
    print(f"Total de questões: {len(df_complexity)}")
    print(df_type)
    print(df_complexity)

    ## Plotar gráficos Pizza
    plt.figure(figsize=(10, 5))
    plt.pie(df_complexity["count"], labels=df_complexity.index, autopct="%1.1f%%")
    plt.title("Complexidade das questões")
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.pie(df_type["count"], labels=df_type.index, autopct="%1.1f%%")
    plt.title("Tipo de questões")
    plt.show()
