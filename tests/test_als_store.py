"""Teste do armazém do ALS (Etapa 3) com dados sintéticos pequenos."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

from src.als_store import ALSStore, persistir
from src.rec_split import build_indices


def _dados(seed=0, n_users=60, n_items=40):
    rng = np.random.default_rng(seed)
    linhas = []
    for u in range(n_users):
        grupo = 0 if u % 2 == 0 else 1                       # dois gostos: itens 0-19 vs 20-39
        itens = rng.choice(np.arange(20) + 20 * grupo, size=12, replace=False)
        for i in itens:
            linhas.append((f"u{u}", 1000 + int(i), int(rng.integers(0, 6)), pd.Timestamp("2020-01-01")))
    df = pd.DataFrame(linhas, columns=["user_id", "book_id", "rating", "date_added"])
    return build_indices(df)


def test_persistir_e_recomendar(tmp_path):
    inter, user_ids, item_ids = _dados()
    p = tmp_path / "als.pkl"
    persistir(inter, user_ids, item_ids, factors=8, alpha=10.0, iters=10, n_demo=10, min_hist=5,
              caminho=p, log=lambda *_: None)
    st = ALSStore(p)
    assert len(st.user_ids) == 10
    u = st.user_ids[0]
    lidos, notas = st.historico(u)
    assert len(lidos) == len(notas) == 12 and notas.min() >= 0 and notas.max() <= 5
    ids, sc = st.recomendar(u, k=5)
    assert not set(ids.tolist()) & set(lidos.tolist())             # nunca recomenda o que já leu
    assert list(sc) == sorted(sc, reverse=True)
    grupo = 0 if int(u[1:]) % 2 == 0 else 1
    certos = sum((int(b) - 1000) // 20 == grupo for b in ids)
    assert certos >= 4                                              # o ALS capta os dois gostos


def test_pontuar_marca_livro_sem_vetor_como_nan(tmp_path):
    inter, user_ids, item_ids = _dados()
    p = tmp_path / "als.pkl"
    persistir(inter, user_ids, item_ids, factors=8, iters=5, n_demo=3, min_hist=5, caminho=p, log=lambda *_: None)
    st = ALSStore(p)
    s = st.pontuar(st.user_ids[0], [1000, 999999])
    assert not np.isnan(s[0]) and np.isnan(s[1])
