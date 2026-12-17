"""
Demonstração de PARTIDA A FRIA com casos concretos do corpus.

  Caso A - usuário novo, sem nenhum histórico  -> ALS não tem vetor; o sistema cai na popularidade.
  Caso B - usuário novo com 1 livro lido       -> "fold-in": o ALS calcula o vetor do usuário na hora,
                                                  sem retreinar, e comparamos com a popularidade.
  Caso C - item novo (livro do corpus que ninguém leu) -> ALS não tem vetor do item e nunca o recomenda;
                                                  o fallback é conteúdo: o TF-IDF do Buscador (vetorial.pkl).

"""
import os
import pickle
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"   # antes de importar numpy

import numpy as np
import pandas as pd
from scipy import sparse

from src.rec_split import build_indices, to_confidence_matrix
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.als import ALSRecommender

K = 10
FACTORS, ALPHA = 256, 10.0     # melhor configuração escolhida na validação
VETORIAL_PKL = "data/processed/vetorial.pkl"


def chave_obra(books: pd.DataFrame) -> pd.Series:
    """Chave de 'mesma obra': título sem a série, minúsculo, sem parênteses."""
    base = books["title_without_series"] if "title_without_series" in books.columns else books["title"]
    return (base.fillna("").str.replace(r"\s*\(.*?\)", "", regex=True)
                .str.lower().str.strip())


def titulo(books_by_id, book_id):
    r = books_by_id.get(int(book_id))
    return f"{r['title']}" if r is not None else f"(book_id {book_id})"


def mostrar(rotulo, item_idx, item_ids, books_by_id):
    print(f"  {rotulo}")
    for pos, it in enumerate(item_idx, 1):
        print(f"    {pos:2d}. {titulo(books_by_id, item_ids[it])}")


def carregar_vetorial(caminho=VETORIAL_PKL):
    """Carrega o VectorialModel do Buscador (TfidfVectorizer + matriz + doc_ids)."""
    with open(caminho, "rb") as f:
        vet = pickle.load(f)
    for attr in ("vectorizer", "doc_ids", "matrix"):
        if not hasattr(vet, attr):
            raise RuntimeError(f"{caminho} não contém um VectorialModel esperado (falta '{attr}').")
    return vet


def demo_c(ids_com_interacao: set, books: pd.DataFrame, vet=None, k=K):
    """Caso C: item do corpus sem interação -> vizinhos por conteúdo no TF-IDF do Buscador."""
    vet = vet if vet is not None else carregar_vetorial()
    books = books.drop_duplicates("book_id").reset_index(drop=True)
    corpo_ids = set(map(int, books["book_id"]))
    pkl_ids = set(map(int, vet.doc_ids))
    print("\n=== CASO C: item novo (livro do corpus sem nenhuma interação) ===")
    print(f"  Conferência do cache: pickle com {len(pkl_ids):,} docs; corpus atual com {len(corpo_ids):,}; "
          f"ids do corpus ausentes no pickle: {len(corpo_ids - pkl_ids):,}; ids do pickle fora do corpus: {len(pkl_ids - corpo_ids):,}")
    if corpo_ids != pkl_ids:
        print("  [AVISO] o vetorial.pkl está desatualizado em relação ao corpus; apague-o e rode o main.py para refazê-lo.")

    sem_inter = books[~books["book_id"].astype(int).isin(ids_com_interacao)]
    print(f"  Livros do corpus sem interação alguma: {len(sem_inter):,}")
    if len(sem_inter) == 0:
        print("  (nenhum)"); return
    alvo = sem_inter.iloc[0]
    bid = int(alvo["book_id"])
    print(f"  Livro: {alvo['title']}  (book_id {bid})")
    desc = str(alvo["description"] or "")
    print(f"  Descrição: {desc[:200]}{'...' if len(desc) > 200 else ''}")
    print("  ALS: o livro nem tem índice na matriz -> jamais aparece em recomendação colaborativa.")
    print("  Fallback: conteúdo (TF-IDF do Buscador, com stemming) -> livros mais parecidos:")

    doc_ids = list(map(int, vet.doc_ids))
    linha = {d: i for i, d in enumerate(doc_ids)}
    # vetor do livro: a linha da matriz (se existe) ou a descrição transformada pelo mesmo vetorizador
    q = vet.matrix[linha[bid]] if bid in linha else vet.vectorizer.transform([desc])
    sims = np.asarray((vet.matrix @ q.T).todense()).ravel()      # linhas já normalizadas -> cosseno

    chave = dict(zip(books["book_id"].astype(int), chave_obra(books)))
    vistos = {chave.get(bid)}
    by_id = books.set_index("book_id")
    n = 0
    for j in np.argsort(-sims):
        d = doc_ids[j]
        if d == bid or d not in chave:
            continue
        if chave[d] in vistos:          # mesma obra (outra edição) ou obra repetida
            continue
        vistos.add(chave[d]); n += 1
        print(f"    {n:2d}. {by_id.loc[d, 'title']}  (sim={sims[j]:.2f})")
        if n == k:
            break


def demo(inter: pd.DataFrame, books: pd.DataFrame, vet=None, factors=FACTORS, alpha=ALPHA, iters=15, casos="ABC"):
    books_by_id = books.drop_duplicates("book_id").set_index("book_id")[["title", "description"]].to_dict("index")
    ids_com_interacao = set(map(int, inter["book_id"].unique()))
    if "A" in casos or "B" in casos:
        inter, user_ids, item_ids = build_indices(inter)
        n_users, n_items = len(user_ids), len(item_ids)
        pop = PopularityRecommender().fit(to_confidence_matrix(inter, n_users, n_items, 0.0))
        vazio = np.array([], dtype=int)

    if "A" in casos:
        print("\n=== CASO A: usuário novo, sem histórico ===")
        print("  ALS: não existe vetor para este usuário -> não dá para pontuar itens.")
        print("  Fallback do sistema: popularidade.")
        mostrar("Recomendação (popularidade)", pop.recommend(-1, vazio, K), item_ids, books_by_id)

    if "B" in casos:
        mat = to_confidence_matrix(inter, n_users, n_items, alpha)
        als = ALSRecommender(factors=factors, regularization=0.01, iterations=iters).fit(mat)
        print("\n=== CASO B: usuário novo com 1 livro lido (fold-in) ===")
        seed_item = int(pop.ranking[len(pop.ranking) // 200])      # ~ top 0,5%: popular, mas não é o nº 1
        print(f"  Livro lido: {titulo(books_by_id, item_ids[seed_item])}")
        row = sparse.csr_matrix(([1.0 + alpha * 5], ([0], [seed_item])), shape=(1, n_items), dtype=np.float32)
        ids, _ = als.model.recommend(0, row, N=K, filter_already_liked_items=True, recalculate_user=True)
        mostrar("ALS (vetor do usuário calculado na hora, sem retreinar)", ids, item_ids, books_by_id)
        mostrar("Popularidade (ignora o livro lido)", pop.recommend(-1, np.array([seed_item]), K), item_ids, books_by_id)

    if "C" in casos:
        demo_c(ids_com_interacao, books, vet)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    sys.path.append(os.getcwd())
    from src.data_loading import load_corpus
    casos = (sys.argv[1] if len(sys.argv) > 1 else "ABC").upper()
    cols = ["book_id"] if casos == "C" else ["user_id", "book_id", "rating", "date_added"]
    inter = pd.read_parquet("data/processed/interactions.parquet", columns=cols)
    books = load_corpus().reset_index(drop=True)
    demo(inter, books, casos=casos)