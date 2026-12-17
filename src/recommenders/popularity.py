"""Baseline obrigatório: recomenda os itens mais populares do treino (não vistos pelo usuário)."""
import numpy as np
from scipy import sparse


class PopularityRecommender:
    def fit(self, train_matrix: sparse.csr_matrix):
        # popularidade = número de usuários distintos que interagiram com o item
        self.item_counts = np.asarray((train_matrix > 0).sum(axis=0)).ravel()
        self.ranking = np.argsort(-self.item_counts, kind="mergesort")  # estável: desempate determinístico
        return self

    def recommend(self, user_idx: int, seen_items: np.ndarray, k: int = 10) -> np.ndarray:
        seen = set(seen_items.tolist())
        out = []
        for it in self.ranking:
            if it not in seen:
                out.append(it)
                if len(out) == k:
                    break
        return np.array(out)

    def score_batch(self, users: np.ndarray) -> np.ndarray:
        """Mesmo score para todos (posição no ranking, negativa); o filtro de itens vistos é feito fora."""
        pos = np.empty(len(self.ranking), dtype=np.float32)
        pos[self.ranking] = -np.arange(len(self.ranking), dtype=np.float32)
        return np.tile(pos, (len(users), 1))