"""Métricas de ranking para avaliação offline: Recall@k (= HitRate@k com 1 item retido), NDCG@k, cobertura."""
import numpy as np
from threadpoolctl import threadpool_limits


def evaluate(recommender, eval_df, seen_by_user: dict, n_items: int, k: int = 10):
    """
    eval_df: DataFrame com user_idx, item_idx (o único item retido de cada usuário).
    seen_by_user: user_idx -> array de itens a EXCLUIR da recomendação (treino [+ validação]).
    Retorna dict com recall@k, ndcg@k, coverage@k, n_users.
    """
    hits, ndcgs = 0, 0.0
    recommended_items = set()
    n = len(eval_df)
    for u, target in zip(eval_df["user_idx"].to_numpy(), eval_df["item_idx"].to_numpy()):
        recs = recommender.recommend(u, seen_by_user.get(u, np.array([], dtype=int)), k)
        recommended_items.update(recs.tolist())
        where = np.where(recs == target)[0]
        if len(where):
            hits += 1
            ndcgs += 1.0 / np.log2(where[0] + 2)  # posição 0 -> 1/log2(2) = 1
    return {
        f"recall@{k}": hits / n,
        f"ndcg@{k}": ndcgs / n,
        f"coverage@{k}": len(recommended_items) / n_items,
        "n_users": n,
    }


def evaluate_batched(recommender, eval_df, seen_csr, n_items: int, k: int = 10, batch_size: int = 256, blas_threads: int = 8):
    """
    Mesma métrica de `evaluate`, mas pontua usuários em LOTES (produto matricial usuários x itens),
    muito mais rápido que um usuário por vez. `recommender.score_batch(users)` devolve (B, n_items).
    seen_csr: matriz CSR usuário x item; os itens com valor != 0 na linha são excluídos da recomendação.
    """
    users = eval_df["user_idx"].to_numpy()
    targets = eval_df["item_idx"].to_numpy()
    hits, ndcg_sum = 0, 0.0
    recommended = np.zeros(n_items, dtype=bool)
    with threadpool_limits(limits=blas_threads, user_api="blas"):
        for i in range(0, len(users), batch_size):
            u = users[i:i + batch_size]
            t = targets[i:i + batch_size]
            scores = recommender.score_batch(u)                      # (B, n_items), cópia gravável
            seen = seen_csr[u].tocoo()
            scores[seen.row, seen.col] = -np.inf                     # exclui itens já vistos
            top = np.argpartition(-scores, k, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
            top = np.take_along_axis(top, order, axis=1)             # top-k ordenado por score
            recommended[top.ravel()] = True
            match = top == t[:, None]
            hit = match.any(axis=1)
            pos = match.argmax(axis=1)
            hits += int(hit.sum())
            ndcg_sum += float((hit / np.log2(pos + 2)).sum())
    n = len(users)
    return {f"recall@{k}": hits / n, f"ndcg@{k}": ndcg_sum / n,
            f"coverage@{k}": float(recommended.sum()) / n_items, "n_users": n}