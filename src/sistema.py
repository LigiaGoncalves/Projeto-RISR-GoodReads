"""
Sistema integrado do Etapa 3: carrega sob demanda o corpus, o BM25 (Etapa 1), o ALS (Etapa 2),
o índice denso e o RAG, e expõe tudo para a interface de linha de comando, a calibração e a avaliação.
Configuração em config_p3.json (limiar do portão de evidência e peso do ALS), gravada por calibrar_recusa.py.
"""
import json
from functools import cached_property
from pathlib import Path

import pandas as pd

CONFIG = Path("config_p3.json")
PADRAO = {"limiar_denso": None, "lam": 0.5, "k_passagens": 5, "min_latino": 0.8}


def ler_config(caminho=CONFIG):
    cfg = dict(PADRAO)
    if Path(caminho).exists():
        cfg.update(json.loads(Path(caminho).read_text(encoding="utf-8")))
    return cfg


class Sistema:
    def __init__(self, config=None, log=print):
        self.config = config or ler_config()
        self.log = log

    @cached_property
    def books(self):
        from src.data_loading import load_corpus
        self.log("  carregando corpus...")
        return load_corpus().drop_duplicates("book_id").reset_index(drop=True)

    @cached_property
    def acervo(self):
        from src.rag import Acervo
        return Acervo(self.books)

    @cached_property
    def chaves(self):
        from src.personalizacao import mapa_chaves
        return mapa_chaves(self.books)

    @cached_property
    def poesia(self):
        from src.personalizacao import detectar_genero
        _, mask = detectar_genero(self.books)
        return set(self.books.loc[mask, "book_id"].astype(int)) if mask is not None else None

    @cached_property
    def index(self):
        from src.personalizacao import carregar_indice_bm25
        self.log("  carregando índice BM25...")
        return carregar_indice_bm25()

    @cached_property
    def store(self):
        from src.als_store import ALSStore
        self.log("  carregando ALS...")
        return ALSStore()

    @cached_property
    def dense(self):
        from src.dense_index import DenseIndex
        self.log("  carregando índice denso e modelo de embeddings...")
        return DenseIndex()

    @cached_property
    def contagens(self):
        self.log("  contando leitores por livro...")
        c = pd.read_parquet("data/processed/interactions.parquet", columns=["book_id"])["book_id"].value_counts()
        return c

    def bm25(self, consulta, k=10):
        from src.models.probabilistico import bm25_search
        return bm25_search(self.index, consulta, top_k=k)

    @cached_property
    def rag(self):
        from src.rag import RAG
        return RAG(self.acervo, self.bm25, self.dense, chaves=self.chaves,
                   limiar_denso=self.config.get("limiar_denso"), k=self.config.get("k_passagens", 5),
                   min_latino=self.config.get("min_latino", 0.8))

    def titulo(self, book_id):
        return self.acervo.titulo(book_id)