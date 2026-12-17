"""
Armazém do ALS: guarda os fatores do modelo escolhido na Etapa 2 (256 fatores, alpha=10)
e de uma amostra de usuários, para a interface pontuar livros sem retreinar.

"""
import pickle
from pathlib import Path

import numpy as np

from src.recommenders.als import ALSRecommender
from src.rec_split import to_confidence_matrix

CAMINHO_PADRAO = Path("data/processed/als_p3.pkl")


def persistir(inter, user_ids, item_ids, factors=256, alpha=10.0, iters=15, reg=0.01,
              n_demo=3000, min_hist=20, seed=42, caminho=CAMINHO_PADRAO, log=print):
    """
    inter: DataFrame enxuto de build_indices (user_idx, item_idx, rating, ...). Treina com todas as interações.
    Grava item_factors + fatores e histórico de n_demo usuários com >= min_hist interações (amostra aleatória).
    """
    n_users, n_items = len(user_ids), len(item_ids)
    mat = to_confidence_matrix(inter, n_users, n_items, alpha)
    als = ALSRecommender(factors=factors, regularization=reg, iterations=iters, seed=seed).fit(mat)

    tamanhos = np.diff(mat.indptr)
    candidatos = np.flatnonzero(tamanhos >= min_hist)
    rng = np.random.default_rng(seed)
    demo = np.sort(rng.choice(candidatos, size=min(n_demo, len(candidatos)), replace=False))

    hist_items, hist_ratings = [], []
    for u in demo:
        ini, fim = mat.indptr[u], mat.indptr[u + 1]
        hist_items.append(np.asarray(item_ids)[mat.indices[ini:fim]])
        hist_ratings.append(((mat.data[ini:fim] - 1.0) / alpha).round().astype(np.int8))   # confiança -> nota

    dados = {
        "config": {"factors": factors, "alpha": alpha, "reg": reg, "iters": iters, "seed": seed,
                   "min_hist": min_hist},
        "item_ids": np.asarray(item_ids),
        "item_factors": np.asarray(als.model.item_factors, dtype=np.float32),
        "user_ids": np.asarray(user_ids)[demo],
        "user_factors": np.asarray(als.model.user_factors, dtype=np.float32)[demo],
        "hist_items": hist_items,
        "hist_ratings": hist_ratings,
    }
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "wb") as f:
        pickle.dump(dados, f, protocol=pickle.HIGHEST_PROTOCOL)
    log(f"[salvo] {caminho}  ({caminho.stat().st_size / 1e6:.0f} MB; {len(demo):,} usuários de demonstração)")
    return dados


class ALSStore:
    def __init__(self, caminho=CAMINHO_PADRAO):
        with open(caminho, "rb") as f:
            d = pickle.load(f)
        self.config = d["config"]
        self.item_ids = np.asarray(d["item_ids"]).astype(np.int64)
        self.item_factors = d["item_factors"]
        self._linha_item = {int(b): i for i, b in enumerate(self.item_ids)}
        self.user_ids = [str(u) for u in d["user_ids"]]
        self._linha_user = {u: i for i, u in enumerate(self.user_ids)}
        self.user_factors = d["user_factors"]
        self.hist_items = d["hist_items"]
        self.hist_ratings = d["hist_ratings"]

    def tem_usuario(self, user_id) -> bool:
        return str(user_id) in self._linha_user

    def historico(self, user_id):
        """(book_ids, notas) do usuário; nota 0 = leu sem avaliar."""
        i = self._linha_user[str(user_id)]
        return self.hist_items[i].astype(np.int64), self.hist_ratings[i]

    def pontuar(self, user_id, book_ids) -> np.ndarray:
        """Score ALS de cada livro candidato; NaN para livros sem vetor (sem interação no treino: partida a frio)."""
        uf = self.user_factors[self._linha_user[str(user_id)]]
        out = np.full(len(book_ids), np.nan, dtype=np.float32)
        linhas = np.array([self._linha_item.get(int(b), -1) for b in book_ids])
        ok = linhas >= 0
        out[ok] = self.item_factors[linhas[ok]] @ uf
        return out

    def recomendar(self, user_id, k=10):
        """Top-k livros (book_id, score) que o usuário ainda não leu."""
        uf = self.user_factors[self._linha_user[str(user_id)]]
        scores = self.item_factors @ uf
        vistos = np.fromiter((self._linha_item[int(b)] for b in self.historico(user_id)[0]), dtype=np.int64)
        scores[vistos] = -np.inf
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return self.item_ids[top], scores[top]
