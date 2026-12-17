"""Teste de fumaça da interface: despacho de comandos com um sistema falso."""
import numpy as np
import pandas as pd

import cli


class StoreF:
    user_ids = ["u1"]
    def tem_usuario(self, u): return u == "u1"
    def historico(self, u): return np.array([1, 2]), np.array([5, 0])
    def pontuar(self, u, ids): return np.array([0.1 * i for i, _ in enumerate(ids)], dtype=np.float32)
    def recomendar(self, u, k=10): return np.array([3, 4]), np.array([0.9, 0.8])


class RagF:
    ultima = None

    def perguntar(self, p):
        RagF.ultima = p
        return {"resposta": "A [1].", "recusou": False, "recusa_pelo_portao": False, "citacoes": [1],
                "citacoes_invalidas": [], "sem_citacao": False, "consulta_bm25": "kw", "melhor_sim_denso": 0.9,
                "passagens": [{"titulo": "Livro A", "book_id": 1}, {"titulo": "Livro B", "book_id": 2}],
                "tokens_prompt": 900, "seg_total": 12.3}


class SisF:
    store, rag, poesia = StoreF(), RagF(), {2}
    chaves = {}
    contagens = pd.Series({7: 100, 8: 50})
    index = None
    class acervo:
        @staticmethod
        def descricao(b, n=500): return f"sinopse do livro {b}"
    def titulo(self, b): return f"T{int(b)}"


def test_fluxo_de_comandos(capsys, monkeypatch):
    import src.personalizacao as P
    monkeypatch.setattr(P, "candidatos", lambda index, c, chaves, pool=100:
                        pd.DataFrame({"book_id": [10, 11, 12], "bm25": [3.0, 2.0, 1.0]}))
    sis, est = SisF(), {"usuario": None, "lam": 0.5}
    assert cli.executar(sis, est, "usuario u1") and est["usuario"] == "u1"
    cli.executar(sis, est, "buscar heartbreak")
    out = capsys.readouterr().out
    assert "SEM personalização" in out and "Personalizada" in out and "era #" in out
    cli.executar(sis, est, "sinopse 2")
    assert "sinopse do livro 11" in capsys.readouterr().out      # 2º resultado da busca (book_id 11)
    cli.executar(sis, est, "sinopse 99")
    assert "Uso: sinopse" in capsys.readouterr().out
    cli.executar(sis, est, "recomendar 2")
    assert "T3" in capsys.readouterr().out
    cli.executar(sis, est, 'perguntar " Qual livro?"')
    assert RagF.ultima == "Qual livro?"                  # aspas digitadas não vão para a pergunta
    out = capsys.readouterr().out
    assert "A [1]." in out and "✓ Livro A" in out and "tokens do prompt: 900" in out
    cli.executar(sis, est, "trechos 2")
    assert "sinopse do livro 2" in capsys.readouterr().out
    cli.executar(sis, est, "usuario nenhum"); cli.executar(sis, est, "recomendar")
    assert "partida a frio" in capsys.readouterr().out.lower()
    cli.executar(sis, est, "lam 2")
    assert "inválido" in capsys.readouterr().out
    cli.executar(sis, est, "xyz")
    assert "desconhecido" in capsys.readouterr().out
    assert cli.executar(sis, est, "sair") is False