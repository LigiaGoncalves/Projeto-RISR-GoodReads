"""Testes do índice denso (Etapa 3) com um codificador falso: não baixam modelo nenhum."""
import numpy as np
import pandas as pd
import pytest

from src.dense_index import DenseIndex, construir, limpar, selecionar

DESC = "x" * 150   # descrição longa o bastante


def _livros():
    return pd.DataFrame({
        "book_id": [1, 2, 3, 4, 5, 6],
        "title": ["Alpha (Saga, #1)", "Alpha (Saga, #1)", "Beta", "Gamma", "Delta", None],
        "title_without_series": ["Alpha", "Alpha", "Beta", "Gamma", "Delta", None],
        "description": [DESC, DESC, "curta", "<br />" + DESC + "&amp;", DESC, DESC],
    })


def test_limpar_remove_html_e_entidades():
    assert limpar("<i>Hello</i>  <br />world &amp; co") == "Hello world & co"
    assert limpar(None) == ""
    assert limpar(float("nan")) == ""


def test_selecionar_filtra_dedup_e_ordena():
    cont = pd.Series({1: 10, 2: 500, 3: 999, 4: 50, 5: 7})   # livro 6 sem leitores
    sel = selecionar(_livros(), cont, n=10)
    ids = list(sel["book_id"])
    assert 3 not in ids                    # descrição curta demais
    assert ids.count(2) == 1 and 1 not in ids   # duas edições de Alpha: fica a mais lida (id 2)
    assert ids == [2, 4, 5, 6]             # ordem decrescente de leitores; sem título não funde
    assert (sel["texto"].str.len() > 100).all()
    assert "<br" not in sel.loc[sel.book_id == 4, "texto"].iloc[0]


def test_selecionar_respeita_n():
    cont = pd.Series({1: 10, 2: 500, 4: 50, 5: 7})
    assert len(selecionar(_livros(), cont, n=2)) == 2


def _encoder_falso(chamadas=None):
    def enc(textos):
        if chamadas is not None:
            chamadas.append(len(textos))
        out = []
        for t in textos:
            rng = np.random.default_rng(abs(hash(t)) % (2 ** 32))
            v = rng.normal(size=8).astype(np.float32)
            out.append(v / np.linalg.norm(v))
        return np.stack(out)
    return enc


def _sel(n=7):
    return pd.DataFrame({"book_id": np.arange(100, 100 + n), "title": [f"t{i}" for i in range(n)],
                         "texto": [f"texto {i}" for i in range(n)], "n_leitores": np.arange(n, 0, -1)})


def test_construir_e_buscar_acha_o_proprio_texto(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    sel = _sel()
    enc = _encoder_falso()
    E = construir(sel, enc, saida=tmp_path, bloco=3, log=lambda *_: None)
    assert E.shape == (7, 8) and E.dtype == np.float16
    # codificador que trata "query: X" como o documento "passage: X" -> o vizinho nº 1 é o próprio doc
    idx = DenseIndex(tmp_path, encode=lambda ts: enc([t.replace("query: ", "passage: ") for t in ts]))
    ids, sims = idx.search("texto 4", k=3)
    assert ids[0] == 104 and sims[0] > 0.99
    assert list(sims) == sorted(sims, reverse=True)


def test_construir_retoma_sem_recalcular_blocos_prontos(tmp_path):
    sel = _sel()
    construir(sel, _encoder_falso(), saida=tmp_path, bloco=3, log=lambda *_: None)
    antes = np.load(tmp_path / "embeddings.npy")
    (tmp_path / "embeddings.npy").unlink()
    (tmp_path / "emb_0002.npy").unlink()          # simula queda antes do último bloco
    chamadas = []
    construir(sel, _encoder_falso(chamadas), saida=tmp_path, bloco=3, log=lambda *_: None)
    assert chamadas == [1]                        # só o bloco que faltava (1 doc) foi recalculado
    assert np.array_equal(antes, np.load(tmp_path / "embeddings.npy"))


def test_construir_recusa_pasta_de_outra_selecao(tmp_path):
    construir(_sel(7), _encoder_falso(), saida=tmp_path, bloco=3, log=lambda *_: None)
    with pytest.raises(RuntimeError):
        construir(_sel(8), _encoder_falso(), saida=tmp_path, bloco=3, log=lambda *_: None)


def test_bloco_incompleto_nao_conta_como_pronto(tmp_path):
    """Um .tmp.npy deixado por uma queda no meio da gravação não pode ser lido como bloco pronto."""
    sel = _sel()
    construir(sel, _encoder_falso(), saida=tmp_path, bloco=3, log=lambda *_: None)
    (tmp_path / "emb_0001.npy").unlink()
    (tmp_path / "emb_0001.tmp.npy").write_bytes(b"lixo")
    construir(sel, _encoder_falso(), saida=tmp_path, bloco=3, log=lambda *_: None)
    assert np.load(tmp_path / "embeddings.npy").shape[0] == 7
