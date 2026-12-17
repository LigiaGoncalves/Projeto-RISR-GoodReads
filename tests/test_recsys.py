"""Testes do Recomendador: ausência de vazamento no split e correção das métricas."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.rec_split import MIN_INTERACTIONS, build_indices, temporal_leave_last_out, to_confidence_matrix
from src.rec_evaluation import evaluate_batched


@pytest.fixture(scope="module")
def dados():
    rng = np.random.default_rng(0)
    rows = []
    for u in range(300):
        n = int(rng.integers(1, 40))                       # inclui usuários com poucas interações
        itens = rng.choice(200, size=n, replace=False)
        for j, it in enumerate(itens):
            # j//2 gera empates de data de propósito
            rows.append((f"u{u}", int(it), int(rng.integers(0, 6)),
                         pd.Timestamp("2015-01-01") + pd.Timedelta(days=j // 2)))
    df = pd.DataFrame(rows, columns=["user_id", "book_id", "rating", "date_added"])
    slim, uids, iids = build_indices(df)
    return slim, len(uids), len(iids)


def test_ordem_temporal_sem_vazamento(dados):
    slim, _, _ = dados
    train, val, test = temporal_leave_last_out(slim)
    max_train = train.groupby("user_idx")["date_added"].max()
    for u, d_val in zip(val["user_idx"], val["date_added"]):
        assert d_val >= max_train[u]
    d_test = test.set_index("user_idx")["date_added"]
    d_val = val.set_index("user_idx")["date_added"]
    assert (d_test.loc[d_val.index] >= d_val).all()


def test_conjuntos_disjuntos_e_completos(dados):
    slim, _, _ = dados
    train, val, test = temporal_leave_last_out(slim)
    chave = lambda d: set(zip(d["user_idx"], d["item_idx"]))
    assert not chave(train) & chave(val)
    assert not chave(train) & chave(test)
    assert not chave(val) & chave(test)
    assert len(train) + len(val) + len(test) == len(slim)


def test_um_item_de_val_e_um_de_teste_por_usuario_elegivel(dados):
    slim, _, _ = dados
    train, val, test = temporal_leave_last_out(slim)
    contagem = slim.groupby("user_idx").size()
    elegiveis = set(contagem[contagem >= MIN_INTERACTIONS].index)
    assert set(val["user_idx"]) == elegiveis == set(test["user_idx"])
    assert val["user_idx"].is_unique and test["user_idx"].is_unique


def test_usuarios_com_poucas_interacoes_ficam_so_no_treino(dados):
    slim, _, _ = dados
    train, val, test = temporal_leave_last_out(slim)
    contagem = slim.groupby("user_idx").size()
    poucos = set(contagem[contagem < MIN_INTERACTIONS].index)
    assert poucos and not (poucos & set(val["user_idx"])) and not (poucos & set(test["user_idx"]))


# ----------------------- métricas -----------------------
class Fixo:
    """Recomendador de mentira: dá a mesma lista fixa de scores para todos."""
    def __init__(self, scores): self.scores = np.asarray(scores, dtype=np.float32)
    def score_batch(self, users): return np.tile(self.scores, (len(users), 1))


def _avaliar(scores, alvo, vistos=(), k=3):
    n_items = len(scores)
    ev = pd.DataFrame({"user_idx": [0], "item_idx": [alvo]})
    seen = sparse.csr_matrix(([1.0] * len(vistos), ([0] * len(vistos), list(vistos))), shape=(1, n_items))
    return evaluate_batched(Fixo(scores), ev, seen, n_items, k=k)


def test_ndcg_e_recall_posicao_1_e_3():
    scores = [9, 8, 7, 6, 5]                       # ranking: item 0, 1, 2, 3, 4
    r1 = _avaliar(scores, alvo=0)
    assert r1["recall@3"] == 1 and r1["ndcg@3"] == pytest.approx(1.0)
    r3 = _avaliar(scores, alvo=2)
    assert r3["recall@3"] == 1 and r3["ndcg@3"] == pytest.approx(1 / np.log2(4))


def test_item_fora_do_top_k_vale_zero():
    r = _avaliar([9, 8, 7, 6, 5], alvo=4)
    assert r["recall@3"] == 0 and r["ndcg@3"] == 0


def test_itens_vistos_sao_excluidos():
    # item 0 seria o 1º, mas já foi visto: o alvo 1 sobe para a posição 1
    r = _avaliar([9, 8, 7, 6, 5], alvo=1, vistos=[0])
    assert r["ndcg@3"] == pytest.approx(1.0)


def test_cobertura_conta_itens_distintos():
    r = _avaliar([9, 8, 7, 6, 5], alvo=0, k=3)
    assert r["coverage@3"] == pytest.approx(3 / 5)


def test_matriz_de_confianca():
    df = pd.DataFrame({"user_idx": [0, 0], "item_idx": [0, 1], "rating": [0.0, 5.0]})
    m = to_confidence_matrix(df, 1, 2, alpha=10.0).toarray()
    assert m[0, 0] == 1.0 and m[0, 1] == 51.0     # sem nota -> 1; nota 5 -> 1 + 10*5