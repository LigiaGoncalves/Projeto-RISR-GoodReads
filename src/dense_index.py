"""
Índice denso (embeddings) para o RAG.

"""
import hashlib
import html
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_NAME = "intfloat/multilingual-e5-small"
MAX_SEQ = 128
BLOCO = 2000
MIN_DESC_CHARS = 100
N_PADRAO = 100_000
DIR_PADRAO = Path("data/processed/dense")
VERSAO_TEXTO = "v1"          # mude se mudar a forma de montar o texto da passagem

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def limpar(texto) -> str:
    """Remove tags HTML (<br />, <i>...), entidades e espaços repetidos."""
    t = _TAG.sub(" ", "" if texto is None or (isinstance(texto, float) and np.isnan(texto)) else str(texto))
    return _WS.sub(" ", html.unescape(t)).strip()


def chave_obra(books: pd.DataFrame) -> pd.Series:
    """Chave de 'mesma obra' (heurística): título sem série/parênteses, minúsculo (+ autores, se houver a coluna)."""
    base = books["title_without_series"] if "title_without_series" in books.columns else books["title"]
    chave = base.fillna("").astype(str).str.replace(r"\s*\(.*?\)", "", regex=True).str.lower().str.strip()
    if "authors" in books.columns:
        chave = chave + "|" + books["authors"].astype(str)
    vazio = chave.str.startswith("|") | (chave == "")
    return chave.where(~vazio, "id" + books["book_id"].astype(str))   # sem título: não funde com ninguém


def selecionar(books: pd.DataFrame, n_leitores: pd.Series, n: int = N_PADRAO,
               min_chars: int = MIN_DESC_CHARS) -> pd.DataFrame:
    """
    Escolhe os n livros mais lidos entre os elegíveis (descrição >= min_chars), uma edição por obra
    (fica a edição com mais leitores). Devolve DataFrame [book_id, title, texto, n_leitores] na ordem do índice.
    """
    b = books.drop_duplicates("book_id").reset_index(drop=True).copy()
    b["descricao"] = b["description"].map(limpar)
    b = b[b["descricao"].str.len() >= min_chars].copy()
    b["n_leitores"] = b["book_id"].map(n_leitores).fillna(0).astype(np.int64)
    b["obra"] = chave_obra(b)
    b = b.sort_values(["n_leitores", "book_id"], ascending=[False, True], kind="mergesort")
    b = b.drop_duplicates("obra").head(n)
    b["title"] = b["title"].fillna("").astype(str)
    b["texto"] = b["title"] + ". " + b["descricao"]
    return b[["book_id", "title", "texto", "n_leitores"]].reset_index(drop=True)


def carregar_modelo(nome=MODEL_NAME, max_seq=MAX_SEQ):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(nome)
    m.max_seq_length = max_seq
    return m


def encoder_padrao(modelo=None):
    """Função textos -> matriz (n, d) float32 normalizada."""
    m = modelo or carregar_modelo()

    def encode(textos):
        return np.asarray(m.encode(textos, batch_size=32, normalize_embeddings=True,
                                   show_progress_bar=False), dtype=np.float32)
    return encode


def _assinatura(ids: np.ndarray) -> str:
    h = hashlib.sha1(np.asarray(ids, dtype=np.int64).tobytes())
    h.update(f"{MODEL_NAME}|{MAX_SEQ}|{VERSAO_TEXTO}".encode())
    return h.hexdigest()


def construir(sel: pd.DataFrame, encode, saida=DIR_PADRAO, bloco=BLOCO, log=print):
    """
    Codifica as passagens de `sel` em blocos de `bloco` docs; cada bloco vira emb_XXXX.npy (float16).
    Se o processo cair, rodar de novo retoma dos blocos que faltam. Ao fim, junta tudo em embeddings.npy.
    """
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    ids = sel["book_id"].to_numpy(dtype=np.int64)
    ass = _assinatura(ids)
    meta_p = saida / "meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("assinatura") != ass or meta.get("bloco") != bloco:
            raise RuntimeError(f"{saida} contém um índice parcial de outra seleção/configuração. "
                               "Apague a pasta para recomeçar.")
    else:
        sel[["book_id", "title", "n_leitores"]].to_parquet(saida / "manifest.parquet", index=False)
        meta_p.write_text(json.dumps({"assinatura": ass, "modelo": MODEL_NAME, "max_seq": MAX_SEQ,
                                      "n": int(len(ids)), "bloco": bloco, "versao_texto": VERSAO_TEXTO},
                                     indent=2), encoding="utf-8")

    n_blocos = math.ceil(len(sel) / bloco)
    feitos_antes = sum((saida / f"emb_{b:04d}.npy").exists() for b in range(n_blocos))
    if feitos_antes:
        log(f"Retomando: {feitos_antes}/{n_blocos} blocos já prontos.")
    t0, novos = time.time(), 0
    for b in range(n_blocos):
        destino = saida / f"emb_{b:04d}.npy"
        if destino.exists():
            continue
        textos = ["passage: " + t for t in sel["texto"].iloc[b * bloco:(b + 1) * bloco]]
        emb = np.asarray(encode(textos), dtype=np.float16)
        tmp = saida / f"emb_{b:04d}.tmp.npy"
        np.save(tmp, emb)
        os.replace(tmp, destino)                       # só aparece como pronto se foi gravado inteiro
        novos += 1
        restantes = n_blocos - feitos_antes - novos
        eta = (time.time() - t0) / novos * restantes / 60
        log(f"  bloco {b + 1}/{n_blocos} ok  |  faltam ~{eta:.0f} min")

    E = np.concatenate([np.load(saida / f"emb_{b:04d}.npy") for b in range(n_blocos)], axis=0)
    assert E.shape[0] == len(sel), "número de embeddings diferente do número de livros"
    np.save(saida / "embeddings.npy", E)
    log(f"Índice denso pronto: {E.shape[0]:,} x {E.shape[1]} em {saida}")
    return E


class DenseIndex:
    """Busca densa exata: consulta -> top-k livros por cosseno."""

    def __init__(self, pasta=DIR_PADRAO, encode=None):
        pasta = Path(pasta)
        self.manifest = pd.read_parquet(pasta / "manifest.parquet")
        self.ids = self.manifest["book_id"].to_numpy(dtype=np.int64)
        E = np.load(pasta / "embeddings.npy")
        if E.shape[0] != len(self.ids):
            raise RuntimeError("embeddings.npy e manifest.parquet têm tamanhos diferentes.")
        self.E = E.astype(np.float32)                  # float16 em disco, float32 na RAM (~150 MB)
        self._encode = encode

    @property
    def encode(self):
        if self._encode is None:
            self._encode = encoder_padrao()
        return self._encode

    def search(self, consulta: str, k: int = 50):
        """Devolve (book_ids, cossenos) dos k mais próximos, do maior para o menor."""
        q = self.encode(["query: " + consulta])[0]
        sims = self.E @ q
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return self.ids[top], sims[top]
