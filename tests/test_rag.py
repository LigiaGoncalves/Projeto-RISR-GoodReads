"""Testes do RAG (Etapa 3) com Ollama, BM25 e índice denso substituídos por dublês."""
import json

import numpy as np
import pandas as pd
import pytest

from src import rag
from src.rag import (FRASE_RECUSA, RAG, Acervo, extrair_citacoes, fusao_rrf, montar_prompt, recusou)


def _acervo():
    b = pd.DataFrame({"book_id": [1, 2, 3, 4], "title": ["A", "B", "C", "A"],
                      "description": ["<i>Uma</i> história longa " + "x" * 800, "sinopse B", "sinopse C", "ed2"]})
    return Acervo(b)


class DenseFalso:
    def __init__(self, ids, sims):
        self.ids, self.sims = np.array(ids), np.array(sims)

    def search(self, consulta, k=50):
        return self.ids[:k], self.sims[:k]


def _chat_falso(respostas, chamadas=None):
    def chat(mensagens, **kw):
        if chamadas is not None:
            chamadas.append(mensagens)
        return {"texto": respostas.pop(0), "tokens_gerados": 5, "tokens_prompt": 100, "seg_prompt": 1.0,
                "seg_geracao": 1.0, "seg_total": 2.0}
    return chat


def test_fusao_rrf_premia_quem_aparece_nas_duas_listas():
    f = fusao_rrf([(1, 9.0), (2, 8.0), (3, 7.0)], [(3, 0.9), (4, 0.8), (1, 0.7)])
    ordem = [x["book_id"] for x in f]
    assert ordem[0] in (1, 3) and set(ordem[:2]) == {1, 3}
    assert f[-1]["rank_bm25"] is None or f[-1]["rank_denso"] is None
    assert {x["book_id"] for x in f} == {1, 2, 3, 4}


def test_citacoes_validas_e_invalidas():
    assert extrair_citacoes("X [1] e Y [2, 3].", 3) == ([1, 2, 3], [])
    assert extrair_citacoes("X [7] [1]", 3) == ([1], [7])
    assert extrair_citacoes("sem fonte", 3) == ([], [])


def test_recusou_detecta_a_frase_padrao():
    assert recusou(FRASE_RECUSA) and recusou("NÃO ENCONTREI EVIDÊNCIA no corpus")
    assert not recusou("O livro é A [1].")


def test_prompt_numera_trechos_limpa_html_e_corta():
    msgs = montar_prompt("Pergunta?", [{"book_id": 1}, {"book_id": 2}], _acervo())
    u = msgs[-1]["content"]
    assert "[1] Título: A" in u and "[2] Título: B" in u and "<i>" not in u and "…" in u
    assert "Pergunta: Pergunta?" in u and FRASE_RECUSA in msgs[0]["content"]
    assert msgs[-1]["role"] == "user" and msgs[-2]["role"] == "assistant"      # exemplos vêm antes da pergunta real
    assert msgs[-2]["content"] == FRASE_RECUSA                                  # exemplo de recusa presente
    assert "The Clockmaker" not in u                                            # exemplo não vaza para o contexto real


def test_perguntar_fluxo_normal_com_citacao():
    chamadas = []
    r = RAG(_acervo(), lambda q, k: [(1, 5.0), (2, 4.0)], DenseFalso([2, 3], [0.9, 0.8]),
            chat_fn=_chat_falso(["book search", "A trata disso [1]."], chamadas), limiar_denso=0.5, k=3)
    out = r.perguntar("pergunta em português")
    assert out["consulta_bm25"] == "book search" and out["citacoes"] == [1] and not out["recusou"]
    assert not out["sem_citacao"] and out["citacoes_invalidas"] == []
    assert len(chamadas) == 2 and "Contexto:" in chamadas[1][-1]["content"]   # reescrita + resposta


def test_portao_de_evidencia_recusa_sem_chamar_o_modelo():
    chamadas = []
    r = RAG(_acervo(), lambda q, k: [(1, 5.0)], DenseFalso([1], [0.60]),
            chat_fn=_chat_falso(["keywords"], chamadas), limiar_denso=0.80)
    out = r.perguntar("capital da França?")
    assert out["recusou"] and out["recusa_pelo_portao"] and out["resposta"] == FRASE_RECUSA
    assert len(chamadas) == 1                         # só a reescrita; o modelo de resposta não foi chamado


def test_resposta_sem_citacao_e_citacao_invalida_sao_marcadas():
    mk = lambda txt: RAG(_acervo(), lambda q, k: [(1, 5.0)], DenseFalso([2], [0.9]),
                         chat_fn=_chat_falso([txt]), reescrever=False, k=2)
    assert mk("Resposta solta.").perguntar("p")["sem_citacao"]
    o = mk("Resposta [9].").perguntar("p")
    assert o["citacoes_invalidas"] == [9] and o["sem_citacao"]
    o = mk(FRASE_RECUSA).perguntar("p")
    assert o["recusou"] and not o["sem_citacao"]


def test_recuperar_tira_edicoes_repetidas():
    chaves = {1: "a", 4: "a", 2: "b", 3: "c"}
    r = RAG(_acervo(), lambda q, k: [(1, 9.0), (4, 8.0), (2, 7.0)], DenseFalso([3], [0.9]),
            chat_fn=_chat_falso([]), chaves=chaves, reescrever=False, k=3)
    ids = [p["book_id"] for p in r.recuperar("p")[0]]
    assert ids.count(1) + ids.count(4) == 1 and len(ids) == 3


def test_sem_recuperacao_nao_envia_contexto():
    chamadas = []
    r = RAG(_acervo(), None, None, chat_fn=_chat_falso(["resp"], chamadas))
    r.sem_recuperacao("quem escreveu X?")
    assert "Contexto" not in json.dumps(chamadas[0], ensure_ascii=False)


def test_chat_explica_quando_o_ollama_esta_fora(monkeypatch):
    import urllib.error
    def boom(*a, **k):
        raise urllib.error.URLError("recusado")
    monkeypatch.setattr(rag.urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="Ollama não respondeu"):
        rag.chat([{"role": "user", "content": "oi"}])


def test_fracao_latina():
    from src.rag import fracao_latina
    assert fracao_latina("Wuthering Heights") == 1.0
    assert fracao_latina("بلندیهای بادگیر") == 0.0
    assert fracao_latina("1984") == 1.0
    assert 0.3 < fracao_latina("世界の中心 Sekai no Chushin") < 0.9


def _acervo_com_persa():
    b = pd.DataFrame({"book_id": [1, 2, 3], "title": ["Love Story", "بال\u200cهايت را كجا", "Poems"],
                      "description": ["A romance " + "x" * 50, "كتاب عربي " * 10, "Poetry " + "y" * 50]})
    return Acervo(b)


def test_filtro_de_alfabeto_remove_trecho_e_nao_conta_para_o_portao():
    # o trecho persa tem cosseno 0,99; o melhor trecho em alfabeto latino tem 0,70
    r = RAG(_acervo_com_persa(), lambda q, k: [(2, 9.0), (1, 8.0)], DenseFalso([2, 3], [0.99, 0.70]),
            chat_fn=_chat_falso(["x"]), reescrever=False, limiar_denso=0.80, k=5)
    passagens, melhor, _ = r.recuperar("p")
    assert 2 not in [p["book_id"] for p in passagens] and melhor == 0.70
    out = RAG(_acervo_com_persa(), lambda q, k: [(2, 9.0)], DenseFalso([2, 3], [0.99, 0.70]),
              chat_fn=_chat_falso([]), reescrever=False, limiar_denso=0.80).perguntar("p")
    assert out["recusa_pelo_portao"]                      # sem o filtro, 0,99 passaria pelo portão


def test_filtro_pode_ser_desligado():
    r = RAG(_acervo_com_persa(), lambda q, k: [(2, 9.0)], DenseFalso([2], [0.99]),
            chat_fn=_chat_falso([]), reescrever=False, min_latino=0)
    assert [p["book_id"] for p in r.recuperar("p")[0]] == [2]


def test_melhor_similaridade_ignora_trecho_de_outro_alfabeto():
    r = RAG(_acervo_com_persa(), None, DenseFalso([2, 3], [0.99, 0.70]), chat_fn=_chat_falso([]))
    assert r.melhor_similaridade("p") == 0.70
    r.min_latino = 0
    assert r.melhor_similaridade("p") == 0.99