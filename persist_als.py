"""
Treina o ALS escolhido na Etapa 2 (256 fatores, alpha=10) com TODAS as interações e salva os fatores
para a Etapa 3 usar na personalização 

"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"   # o implicit exige 1 thread no BLAS durante o treino

import sys
import time
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
sys.path.append(os.getcwd())

import numpy as np
import pandas as pd

from src.als_store import CAMINHO_PADRAO, ALSStore, persistir
from src.rec_split import build_indices

FACTORS, ALPHA = 256, 10.0


def main():
    t0 = time.time()
    print("Carregando interações...", flush=True)
    inter = pd.read_parquet("data/processed/interactions.parquet",
                            columns=["user_id", "book_id", "rating", "date_added"])
    inter, user_ids, item_ids = build_indices(inter)
    print(f"  {len(inter):,} interações | {len(user_ids):,} usuários | {len(item_ids):,} livros", flush=True)
    persistir(inter, user_ids, item_ids, factors=FACTORS, alpha=ALPHA)
    del inter
    print(f"Treino + gravação: {(time.time() - t0) / 60:.1f} min\n")

    # verificação: 3 usuários, últimos livros lidos e top-5 recomendados
    from src.data_loading import load_corpus
    books = load_corpus().drop_duplicates("book_id").set_index("book_id")["title"]
    st = ALSStore()
    for u in st.user_ids[:3]:
        lidos, notas = st.historico(u)
        print(f"Usuário {u[:8]}…  ({len(lidos)} livros lidos). Alguns lidos:")
        for b, n in list(zip(lidos, notas))[:4]:
            print(f"    nota {n}  {books.get(int(b), '?')}")
        ids, sc = st.recomendar(u, k=5)
        print("  Top-5 ALS:")
        for b, s in zip(ids, sc):
            print(f"    {s:.2f}  {books.get(int(b), '?')}")


if __name__ == "__main__":
    main()
