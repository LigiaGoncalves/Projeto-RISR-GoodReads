import json
import subprocess

import pytest

from src.rag_avaliacao import checar_git, gerar_csv, ler_perguntas, resumir


def _res(i, tipo, recusou=False):
    return {"id": f"P{i}", "tipo": tipo, "pergunta": f"q{i}", "referencia": "",
            "rag": {"resposta": "r [1]", "recusou": recusou, "citacoes": [1]}, "base": {"resposta": "b"}}


def test_ler_perguntas_ignora_exemplo_e_valida(tmp_path):
    p = tmp_path / "q.json"
    p.write_text(json.dumps([{"exemplo": True, "id": "EX", "tipo": "com_evidencia", "pergunta": "x"},
                             {"id": "A", "tipo": "com_evidencia", "pergunta": "q"}]), encoding="utf-8")
    assert [q["id"] for q in ler_perguntas(p)] == ["A"]
    p.write_text(json.dumps([{"id": "A", "tipo": "outro", "pergunta": "q"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        ler_perguntas(p)
    p.write_text(json.dumps([{"id": "A", "tipo": "com_evidencia", "pergunta": "q"},
                             {"id": "A", "tipo": "com_evidencia", "pergunta": "q2"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        ler_perguntas(p)


def test_csv_e_resumo(tmp_path):
    p = tmp_path / "j.csv"
    gerar_csv([_res(1, "com_evidencia"), _res(2, "sem_evidencia", recusou=True)], p)
    texto = p.read_text(encoding="utf-8-sig").splitlines()
    cabecalho = texto[0].split(";")
    assert "rag_correta" in cabecalho and len(texto) == 3
    # a usuária preenche: RAG acertou as duas; a base só a de sem_evidencia
    linhas = [l.split(";") for l in texto]
    for l, (rc, bc) in zip(linhas[1:], [("1", "0"), ("1", "1")]):
        l[cabecalho.index("rag_correta")], l[cabecalho.index("base_correta")] = rc, bc
    p.write_text("\n".join(";".join(l) for l in [linhas[0]] + linhas[1:]), encoding="utf-8-sig")
    r = resumir(p)
    assert r["todas"]["rag_correta"] == (2, 2) and r["todas"]["base_correta"] == (1, 2)
    assert r["sem_evidencia"]["base_correta"] == (1, 1) and r["com_evidencia"]["base_correta"] == (0, 1)
    assert r["todas"]["rag_fundamentada"] == (0, 0)        # coluna não preenchida


def test_resumo_rejeita_valor_diferente_de_0_ou_1(tmp_path):
    p = tmp_path / "j.csv"
    gerar_csv([_res(1, "com_evidencia")], p)
    t = p.read_text(encoding="utf-8-sig").splitlines()
    cab = t[0].split(";"); l = t[1].split(";"); l[cab.index("rag_correta")] = "sim"
    p.write_text("\n".join([t[0], ";".join(l)]), encoding="utf-8-sig")
    with pytest.raises(ValueError):
        resumir(p)


def test_checar_git_exige_commit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    def git(*a): subprocess.run(["git", *a], check=True, capture_output=True)
    git("init"); git("config", "user.email", "t@t"); git("config", "user.name", "t")
    (tmp_path / "avaliacao").mkdir(); (tmp_path / "avaliacao" / "perguntas.json").write_text("[]")
    ok, h, msg = checar_git()
    assert not ok and "avaliacao" in msg                         # arquivo novo, não commitado
    git("add", "avaliacao"); git("commit", "-m", "x")
    ok, h, msg = checar_git()
    assert ok and len(h) == 40
    (tmp_path / "avaliacao" / "perguntas.json").write_text("[1]")
    assert not checar_git()[0]                                    # alterado depois do commit


def test_trechos_md_separa_o_recebido_do_restante(tmp_path):
    import pandas as pd
    from src.rag import Acervo
    from src.rag_avaliacao import gerar_trechos_md
    longa = " ".join(f"palavra{i}" for i in range(200))              # > 500 caracteres
    ac = Acervo(pd.DataFrame({"book_id": [1, 2], "title": ["Longo", "Curto"], "description": [longa, "sinopse curta"]}))
    res = [{"id": "P1", "tipo": "com_evidencia", "pergunta": "q?",
            "rag": {"resposta": "r [1]", "recusou": False, "recusa_pelo_portao": False, "citacoes": [1],
                    "passagens": [{"book_id": 1, "titulo": "Longo"}, {"book_id": 2, "titulo": "Curto"}]},
            "base": {"resposta": "b"}}]
    p = tmp_path / "t.md"
    gerar_trechos_md(res, ac, p)
    texto = p.read_text(encoding="utf-8")
    assert "✓ Longo" in texto and "Restante: palavra" in texto and "palavra199" in texto   # o que foi cortado aparece
    assert "a sinopse coube inteira" in texto                                             # o curto coube inteiro