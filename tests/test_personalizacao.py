"""Testes da personalização (Etapa 3). O BM25 e o ALS são substituídos por dublês simples."""
import numpy as np
import pandas as pd

from src.personalizacao import (candidatos, detectar_genero, mapa_chaves, personalizar,
                                sobreposicao)


class StoreFalso:
    def __init__(self, scores):
        self.scores = scores

    def pontuar(self, user_id, book_ids):
        return np.array([self.scores[user_id].get(b, np.nan) for b in book_ids], dtype=np.float32)


def _cands():
    return pd.DataFrame({"book_id": [1, 2, 3, 4], "bm25": [8.0, 6.0, 4.0, 2.0]})


def test_lam0_mantem_a_busca_e_lam1_segue_o_als():
    st = StoreFalso({"u": {1: 0.1, 2: 0.2, 3: 0.9, 4: 0.5}})
    assert personalizar(_cands(), st, "u", lam=0.0)["book_id"].tolist() == [1, 2, 3, 4]
    assert personalizar(_cands(), st, "u", lam=1.0)["book_id"].tolist() == [3, 4, 2, 1]


def test_usuarios_diferentes_recebem_listas_diferentes():
    st = StoreFalso({"a": {1: 0.0, 2: 0.0, 3: 1.0, 4: 0.9}, "b": {1: 1.0, 2: 0.9, 3: 0.0, 4: 0.0}})
    la = personalizar(_cands(), st, "a", 0.7)["book_id"].tolist()
    lb = personalizar(_cands(), st, "b", 0.7)["book_id"].tolist()
    assert la[0] != lb[0] and la != lb


def test_livro_sem_vetor_recebe_score_neutro():
    st = StoreFalso({"u": {1: 0.0, 2: 1.0, 3: 0.5}})        # livro 4 sem vetor
    df = personalizar(_cands(), st, "u", lam=1.0)
    assert bool(df.loc[df.book_id == 4, "sem_vetor"].iloc[0])
    assert df.loc[df.book_id == 4, "final"].iloc[0] == df.loc[df.book_id == 3, "final"].iloc[0]  # mediana = 0,5


def test_posicoes_antes_e_depois():
    st = StoreFalso({"u": {1: 0.0, 2: 0.0, 3: 1.0, 4: 0.0}})
    df = personalizar(_cands(), st, "u", lam=1.0)
    linha = df[df.book_id == 3].iloc[0]
    assert linha["pos_busca"] == 3 and linha["pos_pers"] == 1


def test_candidatos_tira_edicoes_repetidas_e_respeita_o_pool():
    books = pd.DataFrame({"book_id": [10, 11, 12, 13], "title": ["A", "A", "B", "C"],
                          "title_without_series": ["A", "A", "B", "C"]})
    index = [(10, 9.0), (11, 8.0), (12, 7.0), (13, 6.0)]        # o dublê devolve a lista pronta
    c = candidatos(index, "q", mapa_chaves(books), pool=2, buscar=lambda idx, q, top_k: idx[:top_k])
    assert c["book_id"].tolist() == [10, 12]                      # 11 é outra edição de A


def test_sobreposicao():
    assert sobreposicao([1, 2, 3, 4], [3, 4, 5, 6], k=4) == 0.5
    assert sobreposicao([1, 2], [1, 2], k=2) == 1.0


def test_detectar_genero():
    b = pd.DataFrame({"book_id": [1, 2, 3], "title": ["a", "b", "c"], "genre": ["romance", "poetry", "romance"]})
    col, poesia = detectar_genero(b)
    assert col == "genre" and poesia.tolist() == [False, True, False]
    assert detectar_genero(b.drop(columns="genre")) == (None, None)


def test_avaliar_consulta_mede_o_efeito_da_personalizacao():
    from src.personalizacao import avaliar_consulta
    cands = pd.DataFrame({"book_id": [1, 2, 3, 4], "bm25": [8.0, 6.0, 4.0, 2.0]})
    st = StoreFalso({"a": {1: 0.0, 2: 0.0, 3: 1.0, 4: 0.9}, "b": {1: 1.0, 2: 0.9, 3: 0.0, 4: 0.0}})
    r = avaliar_consulta("q", cands, st, ["a", "b"], lam=1.0, titulos={1: "T1", 2: "T2", 3: "T3", 4: "T4"},
                         n_leitores={1: 100, 2: 90, 3: 5, 4: 4}, poesia={3, 4}, k=2)
    a, b = r["usuarios"]["a"], r["usuarios"]["b"]
    assert [x["book_id"] for x in a["top_pers"]] == [3, 4] and [x["book_id"] for x in b["top_pers"]] == [1, 2]
    assert a["poesia_pers"] == 1.0 and a["poesia_busca"] == 0.0
    assert a["popularidade_mediana_pers"] < a["popularidade_mediana_busca"]
    assert r["sobreposicao_entre_usuarios@k"]["a|b"] == 0.0
    assert a["sobreposicao_busca_pers@k"] == 0.0 and b["sobreposicao_busca_pers@k"] == 1.0
