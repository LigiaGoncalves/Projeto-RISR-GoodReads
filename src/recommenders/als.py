"""Filtragem colaborativa por fatoração de matrizes: ALS para feedback implícito (Hu, Koren & Volinsky, 2008)."""
import numpy as np
from scipy import sparse
from implicit.als import AlternatingLeastSquares


class ALSRecommender:
    def __init__(self, factors=64, regularization=0.01, iterations=15, seed=42):
        self.model = AlternatingLeastSquares(
            factors=factors, regularization=regularization, iterations=iterations,
            random_state=seed, calculate_training_loss=False,
        )

    def fit(self, train_matrix: sparse.csr_matrix):
        self.train_matrix = train_matrix.tocsr()
        self.model.fit(self.train_matrix, show_progress=True)
        return self

    def recommend(self, user_idx: int, seen_items: np.ndarray, k: int = 10) -> np.ndarray:
        # filter_already_liked_items usa train_matrix; aqui filtramos manualmente
        # para poder excluir também itens da validação ao avaliar o teste.
        uf = self.model.user_factors[user_idx]
        scores = self.model.item_factors @ uf
        scores = np.asarray(scores).ravel()
        if len(seen_items):
            scores[seen_items] = -np.inf
        top = np.argpartition(-scores, k)[:k]
        return top[np.argsort(-scores[top])]

    def score_batch(self, users: np.ndarray) -> np.ndarray:
        return self.model.user_factors[users] @ self.model.item_factors.T