"""
Personalização da busca (Etapa 3): o BM25 do Buscador recupera os candidatos e o score do ALS (Etapa 2)
reordena a lista para cada usuário.

"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.dense_index import chave_obra

INDEX_PKL = "data/processed/index.pkl"


def carregar_indice_bm25(caminho=INDEX_PKL):
    """Carrega o InvertedIndex do Buscador (pickle). Aceita o objeto direto ou um dict que o contenha."""
    with open(caminho, "rb") as f:
        obj = pickle.load(f)
    if hasattr(obj, "postings"):
        return obj
    if isinstance(obj, dict):
        for v in obj.values():
            if hasattr(v, "postings"):
                return v
    raise RuntimeError(f"{caminho} não contém um InvertedIndex reconhecível (tipo: {type(obj).__name__}).")


def mapa_chaves(books: pd.DataFrame) -> dict:
    """book_id -> chave de 'mesma obra' (para tirar edições repetidas dos resultados)."""
    b = books.drop_duplicates("book_id").reset_index(drop=True)
    return dict(zip(b["book_id"].astype(int), chave_obra(b)))


def candidatos(index, consulta: str, chaves: dict, pool: int = 100, bruto: int = 300, buscar=None) -> pd.DataFrame:
    """
    BM25 -> até `bruto` resultados; mantém a melhor edição de cada obra; fica com `pool` obras.
    Colunas: book_id, bm25 (ordenado por bm25 decrescente = busca SEM personalização).
    """
    if buscar is None:
        from src.models.probabilistico import bm25_search as buscar     # BM25 do Buscador (Projeto 1)
    achados = buscar(index, consulta, top_k=bruto)
    linhas, vistos = [], set()
    for doc_id, s in achados:
        ch = chaves.get(int(doc_id), f"id{doc_id}")
        if ch in vistos:
            continue
        vistos.add(ch)
        linhas.append((int(doc_id), float(s)))
        if len(linhas) == pool:
            break
    return pd.DataFrame(linhas, columns=["book_id", "bm25"])


def _minmax(x: np.ndarray) -> np.ndarray:
    amp = x.max() - x.min()
    return np.zeros_like(x) if amp == 0 else (x - x.min()) / amp


def personalizar(cands: pd.DataFrame, store, user_id, lam: float = 0.5) -> pd.DataFrame:
    """Devolve os candidatos com als, als_nan (sem vetor), final e as posições antes/depois."""
    df = cands.copy()
    df["als"] = store.pontuar(user_id, df["book_id"].tolist())
    df["sem_vetor"] = df["als"].isna()
    valido = df["als"].dropna()
    als_fill = df["als"].fillna(valido.median() if len(valido) else 0.0).to_numpy(dtype=np.float64)
    bm = _minmax(df["bm25"].to_numpy(dtype=np.float64))
    al = _minmax(als_fill)
    df["final"] = (1 - lam) * bm + lam * al
    df["pos_busca"] = np.arange(1, len(df) + 1)
    df = df.sort_values("final", ascending=False, kind="mergesort").reset_index(drop=True)
    df["pos_pers"] = np.arange(1, len(df) + 1)
    return df


def sobreposicao(a, b, k: int = 10) -> float:
    """|top-k de a ∩ top-k de b| / k  (1 = mesmas k obras, 0 = nenhuma em comum)."""
    return len(set(list(a)[:k]) & set(list(b)[:k])) / k


def detectar_genero(books: pd.DataFrame):
    """
    Procura no corpus uma coluna de gênero (valores textuais que contenham 'romance' e 'poetry').
    Devolve (nome_da_coluna, Series booleana 'é poesia' alinhada a books) ou (None, None).
    """
    for col in books.columns:
        dt = books[col].dtype
        if pd.api.types.is_object_dtype(dt) or pd.api.types.is_string_dtype(dt) or isinstance(dt, pd.CategoricalDtype):
            vals = books[col].dropna().astype(str)
            if len(vals) == 0 or vals.nunique() > 20:
                continue
            baixo = vals.str.lower().unique()
            if any("poetry" in v for v in baixo) and any("romance" in v for v in baixo):
                return col, books[col].astype(str).str.lower().str.contains("poetry")
    return None, None


def avaliar_consulta(consulta, cands, store, usuarios, lam, titulos, n_leitores, poesia=None, k=10) -> dict:
    """
    Compara, para uma consulta, a busca SEM personalização com a personalizada de cada usuário.
    titulos: book_id -> título; n_leitores: book_id -> nº de leitores (popularidade);
    poesia: conjunto de book_id de poesia (ou None se o corpus não traz o gênero).
    """
    base = cands.sort_values("bm25", ascending=False, kind="mergesort")["book_id"].tolist()
    out = {"consulta": consulta, "n_candidatos": int(len(cands)), "lam": lam, "usuarios": {}}
    listas = {}

    def pop_med(ids):
        return float(np.median([n_leitores.get(int(b), 0) for b in ids])) if len(ids) else 0.0

    def frac_poesia(ids):
        return None if poesia is None or not len(ids) else float(np.mean([int(b) in poesia for b in ids]))

    for u in usuarios:
        df = personalizar(cands, store, u, lam)
        top = df.head(k)
        listas[u] = top["book_id"].tolist()
        out["usuarios"][str(u)] = {
            "sobreposicao_busca_pers@k": sobreposicao(base, listas[u], k),
            "popularidade_mediana_busca": pop_med(base[:k]),
            "popularidade_mediana_pers": pop_med(listas[u]),
            "poesia_busca": frac_poesia(base[:k]),
            "poesia_pers": frac_poesia(listas[u]),
            "sem_vetor_no_topo": int(top["sem_vetor"].sum()),
            "top_pers": [{"book_id": int(r.book_id), "titulo": titulos.get(int(r.book_id), "?"),
                          "pos_busca": int(r.pos_busca), "pos_pers": int(r.pos_pers)} for r in top.itertuples()],
        }
    out["top_busca"] = [{"book_id": int(b), "titulo": titulos.get(int(b), "?")} for b in base[:k]]
    us = list(usuarios)
    out["sobreposicao_entre_usuarios@k"] = {f"{a}|{b}": sobreposicao(listas[a], listas[b], k)
                                            for i, a in enumerate(us) for b in us[i + 1:]}
    return out
