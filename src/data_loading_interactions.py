"""
Carrega as interações do Goodreads (romance + poetry) e restringe ao corpus
já validado no Projeto 1 (295.311 livros em inglês, deduplicados).
"""
import duckdb
import numpy as np
import pandas as pd
from pathlib import Path

import os


# Garante que o cwd seja a raiz do projeto, não a pasta src/,
# independente de onde o Interactive do VS Code iniciar o kernel.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
print(f"Diretório de trabalho ajustado para: {os.getcwd()}")

DB_PATH = Path(r"C:\Users\Ligia\Downloads\goodreads.duckdb")  # mesmo banco do Projeto 1

def load_valid_book_ids() -> set[int]:
    """Reaproveita o corpus já filtrado do buscador (mesmo src/ do projeto)."""
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parent))  # adiciona a própria pasta src/
    from data_loading import load_corpus
    books = load_corpus()
    return set(books["book_id"].astype(int))

def load_interactions(restrict_to_corpus: bool = True) -> pd.DataFrame:
    con = duckdb.connect(str(DB_PATH))

    # Evita estourar memória em consultas pesadas: deixa o DuckDB usar disco se precisar
    con.execute("PRAGMA memory_limit='4GB'")
    con.execute(f"PRAGMA temp_directory='{DB_PATH.parent / 'duckdb_tmp'}'")

    if restrict_to_corpus:
        valid_ids = load_valid_book_ids()
        valid_df = pd.DataFrame({"book_id": list(valid_ids)})
        con.register("valid_books", valid_df)
        filtro = "WHERE CAST(book_id AS BIGINT) IN (SELECT book_id FROM valid_books)"
    else:
        filtro = ""

    # Filtro E deduplicação feitos em SQL (GROUP BY), antes de trazer para o pandas.
    # MAX(rating)/MAX(is_read) pega o melhor sinal; MAX(date_added) pega a data mais recente.
    query = f"""
        SELECT
            user_id,
            CAST(book_id AS BIGINT) AS book_id,
            MAX(rating) AS rating,
            MAX(is_read) AS is_read,
            MAX(CAST(TRY_STRPTIME(date_added, '%a %b %d %H:%M:%S %z %Y') AS TIMESTAMP)) AS date_added
        FROM interactions
        {filtro}
        GROUP BY user_id, book_id
    """

    df = con.execute(query).fetchdf()
    con.close()
    print(f"Interações carregadas (já filtradas e deduplicadas): {len(df):,}")

    return df


def report_matrix_stats(df: pd.DataFrame) -> None:
    n_users = df["user_id"].nunique()
    n_items = df["book_id"].nunique()
    n_interactions = len(df)
    density = n_interactions / (n_users * n_items)

    print("\n=== Matriz usuário-item (corpus do Projeto 1) ===")
    print(f"Usuários: {n_users:,} | Itens: {n_items:,} | Interações: {n_interactions:,}")
    print(f"Densidade: {density:.6%} | Esparsidade: {1 - density:.4%}")

    # Concentração de popularidade
    pop = df["book_id"].value_counts()
    total = pop.sum()
    print("\n--- Concentração de popularidade ---")
    for pct in [1, 5, 10, 20]:
        k = max(1, int(len(pop) * pct / 100))
        share = pop.iloc[:k].sum() / total
        print(f"Top {pct}% dos livros ({k:,} itens) concentram {share:.1%} das interações")

    sorted_pop = np.sort(pop.values)
    n = len(sorted_pop)
    cum = np.cumsum(sorted_pop)
    gini = (2 * np.sum(np.arange(1, n + 1) * sorted_pop) - (n + 1) * cum[-1]) / (n * cum[-1])
    print(f"Coeficiente de Gini: {gini:.3f}  (0 = tudo igual, 1 = tudo concentrado em 1 item)")

    # Sinal implícito x explícito
    sem_rating = (df["rating"] == 0).mean()
    print(f"\nInterações sem rating explícito (rating=0): {sem_rating:.1%}")
    print(f"Rating médio considerando só quem avaliou: {df.loc[df['rating'] > 0, 'rating'].mean():.2f}")

    # Distribuição de interações por usuário (cold-start de usuário)
    por_usuario = df.groupby("user_id").size()
    for n in [1, 2, 5]:
        print(f"Usuários com <= {n} interações: {(por_usuario <= n).mean():.1%}")


if __name__ == "__main__":
    df = load_interactions(restrict_to_corpus=True)
    report_matrix_stats(df)
    df.to_parquet("data/processed/interactions.parquet", index=False)
    print("\nSalvo em data/processed/interactions.parquet")