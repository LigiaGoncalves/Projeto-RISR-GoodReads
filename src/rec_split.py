"""
Split temporal leave-one-last-out por usuário, sem vazamento entre usuários-alvo.

Para cada usuário elegível (>= MIN_INTERACTIONS interações), ordenado por date_added:
  - última interação              -> TESTE
  - penúltima interação           -> VALIDAÇÃO
  - todas as anteriores           -> TREINO
Usuários com menos que MIN_INTERACTIONS têm tudo no treino (ajudam o modelo,
mas não são avaliados; também servem de exemplo de usuário "frio").
"""
import numpy as np
import pandas as pd
from scipy import sparse

MIN_INTERACTIONS = 5


def build_indices(df: pd.DataFrame):
    """
    Mapeia user_id/book_id para índices 0..N-1 (necessário para matrizes esparsas).
    Devolve um DataFrame ENXUTO (int32/float32, sem colunas de texto) para economizar memória.
    """
    user_idx, user_ids = pd.factorize(df["user_id"])
    item_idx, item_ids = pd.factorize(df["book_id"])
    slim = pd.DataFrame({
        "user_idx": user_idx.astype(np.int32),
        "item_idx": item_idx.astype(np.int32),
        "rating": df["rating"].to_numpy(dtype=np.float32),
        "date_added": df["date_added"].to_numpy(),
    })
    return slim, np.asarray(user_ids), np.asarray(item_ids)


def temporal_leave_last_out(df: pd.DataFrame, min_interactions: int = MIN_INTERACTIONS):
    """
    Retorna (train, val, test) como DataFrames. Espera colunas user_idx, item_idx, date_added.
    Linhas com date_added nulo vão para o treino (não dá para posicioná-las no tempo).
    """
    df = df.copy()
    n_por_user = df.groupby("user_idx")["item_idx"].transform("size")
    elegivel = (n_por_user >= min_interactions) & df["date_added"].notna()

    # Só ordena/posiciona as linhas elegíveis; o resto fica no treino
    el = df[elegivel].sort_values(["user_idx", "date_added", "item_idx"], kind="mergesort")
    # posição contada a partir do fim: 0 = última, 1 = penúltima
    pos_fim = el.groupby("user_idx").cumcount(ascending=False)

    test = el[pos_fim == 0]
    val = el[pos_fim == 1]
    train = pd.concat([df[~elegivel], el[pos_fim >= 2]], ignore_index=True)
    return train, val.reset_index(drop=True), test.reset_index(drop=True)


def to_confidence_matrix(df: pd.DataFrame, n_users: int, n_items: int, alpha: float = 10.0):
    """
    Matriz CSR usuário x item com confiança c = 1 + alpha * rating (rating 0 -> c = 1).
    Toda interação existente é uma preferência positiva (feedback implícito).
    """
    conf = 1.0 + alpha * df["rating"].to_numpy(dtype=np.float32)
    return sparse.csr_matrix(
        (conf.astype(np.float32), (df["user_idx"].to_numpy(), df["item_idx"].to_numpy())),
        shape=(n_users, n_items),
    )