"""
Avaliação do RAG (Etapa 3): mesmas perguntas respondidas COM recuperação (RAG) e pelo MESMO modelo SEM recuperação.

"""
import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
sys.path.append(os.getcwd())

from src.rag_avaliacao import (COLUNAS_JULGAMENTO, MIN_PERGUNTAS, MODELO_CRITERIOS, MODELO_PERGUNTAS, PASTA,
                               checar_git, gerar_csv, gerar_trechos_md, ler_perguntas, resumir)

RESPOSTAS = Path("ri_outputs/rag_respostas.json")
CSV = Path("ri_outputs/rag_julgamento.csv")
TRECHOS = Path("ri_outputs/rag_trechos.md")


def criar_modelos():
    PASTA.mkdir(exist_ok=True)
    for nome, conteudo in (("criterios.md", MODELO_CRITERIOS),
                           ("perguntas.json", json.dumps(MODELO_PERGUNTAS, ensure_ascii=False, indent=2))):
        p = PASTA / nome
        if p.exists():
            print(f"{p} já existe; não sobrescrevi.")
        else:
            p.write_text(conteudo, encoding="utf-8"); print(f"criado {p}")


def rodar(forcar):
    qs = ler_perguntas()
    if len(qs) < MIN_PERGUNTAS:
        sys.exit(f"Só {len(qs)} perguntas em avaliacao/perguntas.json; o roteiro pede pelo menos {MIN_PERGUNTAS}.")
    if not any(q["tipo"] == "sem_evidencia" for q in qs):
        sys.exit("Nenhuma pergunta 'sem_evidencia': sem elas não dá para avaliar a recusa.")
    criterios = (PASTA / "criterios.md").read_text(encoding="utf-8") if (PASTA / "criterios.md").exists() else ""
    if "[SUAS PALAVRAS" in criterios or not criterios.strip():
        sys.exit("avaliacao/criterios.md ainda tem marcadores [SUAS PALAVRAS] ou está vazio: defina os critérios antes.")
    ok, commit, msg = checar_git()
    if not ok:
        sys.exit(f"Commite ANTES de rodar ({msg}).\n  git add avaliacao src/rag.py config_p3.json && git commit -m \"Congela critérios, perguntas, prompt e limiar do RAG\"")
    if CSV.exists() and not forcar:
        sys.exit(f"{CSV} já existe (pode ter seus julgamentos). Use --forcar só se quiser refazer tudo.")

    from src.sistema import Sistema
    sis = Sistema()
    rag = sis.rag
    print(f"Commit dos critérios e perguntas: {commit[:10]} | limiar_denso={sis.config.get('limiar_denso')}")
    resultados = []
    for i, q in enumerate(qs, 1):
        t0 = time.time()
        r = rag.perguntar(q["pergunta"])
        b = rag.sem_recuperacao(q["pergunta"])
        resultados.append({"id": q["id"], "tipo": q["tipo"], "pergunta": q["pergunta"],
                           "referencia": q.get("referencia", ""), "rag": r, "base": b})
        print(f"  [{i}/{len(qs)}] {q['id']} ({time.time() - t0:.0f}s)  RAG: {r['resposta'][:70]!r}")
    RESPOSTAS.parent.mkdir(exist_ok=True)
    RESPOSTAS.write_text(json.dumps({
        "commit_criterios": commit, "data": datetime.datetime.now().isoformat(timespec="seconds"),
        "config": sis.config, "resultados": resultados}, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    gerar_csv(resultados, CSV)
    gerar_trechos_md(resultados, sis.acervo, TRECHOS)
    print(f"\n[salvo] {RESPOSTAS}\n[salvo] {TRECHOS}  <- apoio: trechos recebidos pelo modelo e o restante da sinopse"
          f"\n[salvo] {CSV}  <- preencha as colunas {COLUNAS_JULGAMENTO} com 0 ou 1 (SEU julgamento), "
          "depois rode: python rag_avaliar.py --resumir")


def mostrar_resumo():
    res = resumir(CSV)
    for grupo, d in res.items():
        print(f"\n{grupo} (n={d['n']})")
        for c in COLUNAS_JULGAMENTO:
            a, n = d[c]
            print(f"   {c:20s} {a}/{n}" + (f"  = {a / n:.0%}" if n else "  (sem julgamentos)"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--criar-modelos", action="store_true")
    ap.add_argument("--resumir", action="store_true")
    ap.add_argument("--forcar", action="store_true")
    a = ap.parse_args()
    if a.criar_modelos:
        criar_modelos()
    elif a.resumir:
        mostrar_resumo()
    else:
        rodar(a.forcar)