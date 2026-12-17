"""
Personalização da busca (Etapa 3): BM25 (Etapa 1) reordenado pelo score do ALS (Etapa 2).
Compara, para 5 consultas e >= 2 usuários, a busca SEM personalização com a personalizada.

Pré-requisitos: persist_als.py já rodado (data/processed/als_p3.pkl).
Resultado completo em ri_outputs/personalizacao.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
sys.path.append(os.getcwd())

import numpy as np
import pandas as pd

from src.als_store import ALSStore
from src.personalizacao import (avaliar_consulta, candidatos, carregar_indice_bm25, detectar_genero,
                                mapa_chaves)

# ---------------------------------------------------------------------------------------------

CONSULTAS = ["love", "heartbreak", "grief and loss", "summer", "wuthering heights"]
USUARIOS = ['c5bf380ef080d3f8f95ecbe12c3acc3b', '0c227a9ec50e9b72403537db2641badb', '1d91ebcc37b5e26648b5857f357253e2']

# ---------------------------------------------------------------------------------------------
LAM_PADRAO = 0.5
K = 10
OUT = Path("ri_outputs/personalizacao.json")


def carregar_tudo():
    from src.data_loading import load_corpus
    print("Carregando corpus, índice BM25, ALS e popularidade...", flush=True)
    books = load_corpus().drop_duplicates("book_id").reset_index(drop=True)
    titulos = dict(zip(books["book_id"].astype(int), books["title"].fillna("?")))
    col, mask = detectar_genero(books)
    poesia = set(books.loc[mask, "book_id"].astype(int)) if mask is not None else None
    print(f"  coluna de gênero: {col!r}" if col else "  [aviso] não achei coluna de gênero (romance/poetry) no corpus; "
          f"colunas: {list(books.columns)}")
    index = carregar_indice_bm25()
    store = ALSStore()
    cont = pd.read_parquet("data/processed/interactions.parquet", columns=["book_id"])["book_id"].value_counts()
    return books, titulos, poesia, index, store, cont.to_dict()


def perfis(store, poesia, titulos):
    """Para cada usuário de demonstração: nº de livros, % de poesia e livros mais bem avaliados."""
    linhas = []
    for u in store.user_ids:
        ids, notas = store.historico(u)
        share = float(np.mean([int(b) in poesia for b in ids])) if poesia is not None else np.nan
        linhas.append((u, len(ids), share, ids, notas))
    return linhas


def mostrar_perfil(linha, titulos, n=5):
    u, tam, share, ids, notas = linha
    ordem = np.argsort(-notas.astype(int), kind="mergesort")[:n]
    print(f"  usuário {u}  | {tam} livros | poesia: {share:.0%}" if not np.isnan(share) else f"  usuário {u} | {tam} livros")
    for i in ordem:
        print(f"      nota {int(notas[i])}  {titulos.get(int(ids[i]), '?')}")


def auto_usuarios(perf):
    """Mais 'poeta' (maior % de poesia; empate -> mais livros) e um leitor só de romance com muitos livros (<= 300)."""
    poeta = max(perf, key=lambda p: (p[2], p[1]))
    so_romance = max((p for p in perf if p[2] == 0 and p[1] <= 300), key=lambda p: p[1])
    return [poeta[0], so_romance[0]]


def rodar(consultas, usuarios, lam, index, chaves, store, titulos, cont, poesia):
    resultados = []
    for c in consultas:
        cands = candidatos(index, c, chaves, pool=100)
        if len(cands) < 20:
            print(f"  [aviso] '{c}' devolveu só {len(cands)} candidatos; a personalização tem pouco o que reordenar.")
        resultados.append(avaliar_consulta(c, cands, store, usuarios, lam, titulos, cont, poesia, k=K))
    return resultados


def imprimir(r):
    print(f"\n{'=' * 90}\nConsulta: '{r['consulta']}'  ({r['n_candidatos']} obras candidatas, lam={r['lam']})")
    print("  Busca SEM personalização (BM25):")
    for i, x in enumerate(r["top_busca"], 1):
        print(f"    {i:2d}. {x['titulo']}")
    for u, d in r["usuarios"].items():
        print(f"  Personalizada para {u[:10]}…  (sobreposição com a busca: {d['sobreposicao_busca_pers@k']:.1f}; "
              f"popularidade mediana {d['popularidade_mediana_busca']:,.0f} -> {d['popularidade_mediana_pers']:,.0f}"
              + (f"; poesia no top-10 {d['poesia_busca']:.0%} -> {d['poesia_pers']:.0%}" if d["poesia_pers"] is not None else "")
              + f"; sem vetor ALS: {d['sem_vetor_no_topo']})")
        for i, x in enumerate(d["top_pers"], 1):
            seta = "=" if x["pos_busca"] == i else ("▲" if x["pos_busca"] > i else "▼")
            print(f"    {i:2d}. {x['titulo']}   [{seta} era #{x['pos_busca']}]")
    for par, v in r["sobreposicao_entre_usuarios@k"].items():
        print(f"  Sobreposição entre as listas personalizadas dos usuários ({par[:8]}… | …): {v:.1f}")


def varrer_lam(consultas, usuarios, index, chaves, store, titulos, cont, poesia):
    print("\nVarredura de lam (média sobre consultas x usuários):")
    print("  lam | sobrep. busca-pers | sobrep. entre usuários | popularidade mediana | % poesia no top-10")
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        rs = rodar(consultas, usuarios, lam, index, chaves, store, titulos, cont, poesia)
        s1 = np.mean([d["sobreposicao_busca_pers@k"] for r in rs for d in r["usuarios"].values()])
        s2 = np.mean([v for r in rs for v in r["sobreposicao_entre_usuarios@k"].values()]) if len(usuarios) > 1 else float("nan")
        pop = np.mean([d["popularidade_mediana_pers"] for r in rs for d in r["usuarios"].values()])
        po = [d["poesia_pers"] for r in rs for d in r["usuarios"].values() if d["poesia_pers"] is not None]
        print(f"  {lam:.2f} | {s1:18.2f} | {s2:22.2f} | {pop:20,.0f} | {np.mean(po):.0%}" if po else
              f"  {lam:.2f} | {s1:18.2f} | {s2:22.2f} | {pop:20,.0f} | -")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perfil", action="store_true")
    ap.add_argument("--lam", type=float, default=LAM_PADRAO)
    ap.add_argument("--varrer-lam", action="store_true")
    args = ap.parse_args()

    books, titulos, poesia, index, store, cont = carregar_tudo()
    chaves = mapa_chaves(books)
    perf = perfis(store, poesia, titulos)

    if args.perfil:
        print(f"\n{len(perf)} usuários de demonstração. Ordenados por % de poesia no histórico.\n")
        if poesia is not None:
            ordenado = sorted(perf, key=lambda p: (-p[2], -p[1]))
            print("--- Mais poesia ---");  [mostrar_perfil(p, titulos) for p in ordenado[:4]]
            print("\n--- Só romance (maiores históricos até 300 livros) ---")
            so_rom = sorted((p for p in perf if p[2] == 0 and p[1] <= 300), key=lambda p: -p[1])
            [mostrar_perfil(p, titulos) for p in so_rom[:4]]
        else:
            [mostrar_perfil(p, titulos) for p in perf[:8]]
        print("\nCopie os ids escolhidos para USUARIOS no topo do arquivo.")
        return

    usuarios = USUARIOS or (auto_usuarios(perf) if poesia is not None else [])
    if not usuarios:
        print("Defina USUARIOS (rode antes com --perfil).")
        return
    for u in usuarios:
        if not store.tem_usuario(u):
            sys.exit(f"Usuário {u!r} não está em als_p3.pkl (só há usuários de demonstração).")
    print(f"Usuários: {usuarios}" + ("  (escolha automática)" if not USUARIOS else ""))

    if args.varrer_lam:
        varrer_lam(CONSULTAS, usuarios, index, chaves, store, titulos, cont, poesia)
        return

    resultados = rodar(CONSULTAS, usuarios, args.lam, index, chaves, store, titulos, cont, poesia)
    for r in resultados:
        imprimir(r)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"lam": args.lam, "usuarios": usuarios, "resultados": resultados},
                              ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\n[salvo] {OUT}")


if __name__ == "__main__":
    main()
