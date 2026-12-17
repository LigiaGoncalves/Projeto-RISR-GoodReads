"""
Constrói o índice denso do RAG (Projeto 3): 100 mil livros mais lidos, uma edição por obra.

Uso:
  python build_dense_index.py --testar    # teste rápido: 200 livros, pasta separada (~1-2 min); rode ANTES
  python build_dense_index.py             # índice completo (~1 h); pode interromper e rodar de novo: retoma

"""
import argparse
import os
import sys
import time
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
sys.path.append(os.getcwd())

import pandas as pd

from src.dense_index import (DIR_PADRAO, N_PADRAO, DenseIndex, carregar_modelo, construir,
                             encoder_padrao, selecionar)

CONSULTAS_TESTE = [
    "a love story set in a small coastal town in summer",
    "poems about grief and loss",
    "enemies to lovers romance in a fantasy world",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testar", action="store_true", help="200 livros, pasta data/processed/dense_teste")
    ap.add_argument("--n", type=int, default=N_PADRAO)
    args = ap.parse_args()

    from src.data_loading import load_corpus
    print("Carregando corpus e contagem de leitores...", flush=True)
    books = load_corpus().reset_index(drop=True)
    print(f"  colunas do corpus: {list(books.columns)}")
    cont = pd.read_parquet("data/processed/interactions.parquet", columns=["book_id"])["book_id"].value_counts()

    n = 200 if args.testar else args.n
    sel = selecionar(books, cont, n=n)
    elegiveis = int((books.drop_duplicates('book_id')["description"].map(lambda x: len(str(x or ""))) >= 100).sum())
    print(f"  livros no corpus: {books['book_id'].nunique():,} | com descrição >= 100 caracteres: ~{elegiveis:,} "
          f"| selecionados: {len(sel):,} (mín. de leitores na seleção: {int(sel['n_leitores'].min()):,})")
    for col in ("genre", "genres", "source_genre", "gender"):
        if col in books.columns:
            g = books.drop_duplicates("book_id").set_index("book_id")[col].reindex(sel["book_id"])
            print(f"  composição da seleção por '{col}':\n{g.value_counts(normalize=True).head(5).round(3).to_string()}")
            break

    pasta = Path("data/processed/dense_teste") if args.testar else DIR_PADRAO
    print("Carregando modelo de embeddings...", flush=True)
    encode = encoder_padrao(carregar_modelo())
    t0 = time.time()
    construir(sel, encode, saida=pasta, bloco=100 if args.testar else 2000)
    print(f"Tempo desta execução: {(time.time() - t0) / 60:.1f} min")

    print("\nVerificação rápida (3 consultas):")
    idx = DenseIndex(pasta, encode=encode)
    titulos = books.drop_duplicates("book_id").set_index("book_id")["title"]
    for c in CONSULTAS_TESTE:
        ids, sims = idx.search(c, k=5)
        print(f"  '{c}'")
        for i, s in zip(ids, sims):
            print(f"     {s:.3f}  {titulos.get(int(i), '?')}")


if __name__ == "__main__":
    main()
