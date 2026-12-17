"""
Projeto 2 - Recomendador. Protocolo:
  1) split temporal leave-one-last-out por usuário (treino / validação / teste)
  2) hiperparâmetros do ALS escolhidos SÓ na validação (modelo treinado no treino)
  3) refit em treino+validação e avaliação no TESTE uma única vez, junto com a popularidade
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.rec_split import build_indices, temporal_leave_last_out, to_confidence_matrix
from src.rec_evaluation import evaluate
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.als import ALSRecommender

K = 10
N_EVAL_USERS = 50_000
SEED = 42
GRID = {"factors": [64, 128, 256], "alpha": [1.0, 10.0]}   # regularização e iterações fixas (ver README)
REG, ITERS = 0.01, 15


def seen_dict(matrix):
    """user_idx -> itens já vistos (índices das colunas não nulas da linha)."""
    csr = matrix.tocsr()
    return {u: csr.indices[csr.indptr[u]:csr.indptr[u + 1]] for u in range(csr.shape[0])}


def run(df: pd.DataFrame, n_eval_users=N_EVAL_USERS, grid=GRID, iters=ITERS, out_path=None):
    df, user_ids, item_ids = build_indices(df)
    n_users, n_items = len(user_ids), len(item_ids)
    train, val, test = temporal_leave_last_out(df)
    print(f"treino={len(train):,} | validação={len(val):,} | teste={len(test):,} | usuários avaliáveis={len(test):,}")
    print(f"itens do teste que não aparecem no treino (inalcançáveis): "
          f"{(~test['item_idx'].isin(train['item_idx'])).mean():.1%}")

    # amostra fixa de usuários, a MESMA para todos os modelos e para validação/teste
    rng = np.random.default_rng(SEED)
    users = np.sort(rng.choice(test["user_idx"].unique(), size=min(n_eval_users, len(test)), replace=False))
    val_s, test_s = val[val["user_idx"].isin(users)], test[test["user_idx"].isin(users)]

    # ---------- 2) escolha de hiperparâmetros na VALIDAÇÃO ----------
    results_val = []
    pop_val = PopularityRecommender().fit(to_confidence_matrix(train, n_users, n_items, 0.0))
    seen_train = seen_dict(to_confidence_matrix(train, n_users, n_items, 0.0))
    results_val.append({"modelo": "popularidade", **evaluate(pop_val, val_s, seen_train, n_items, K)})
    best = None
    for factors, alpha in itertools.product(grid["factors"], grid["alpha"]):
        t0 = time.time()
        als = ALSRecommender(factors=factors, regularization=REG, iterations=iters)
        als.fit(to_confidence_matrix(train, n_users, n_items, alpha))
        m = evaluate(als, val_s, seen_train, n_items, K)
        m.update(modelo="als", factors=factors, alpha=alpha, segundos=round(time.time() - t0))
        results_val.append(m); print(m)
        if best is None or m[f"ndcg@{K}"] > best[f"ndcg@{K}"]:
            best = m
    print("melhor config na validação:", {k: best[k] for k in ("factors", "alpha")})

    # ---------- 3) TESTE (uma única vez) ----------
    train_val = pd.concat([train, val], ignore_index=True)
    mat_tv_bin = to_confidence_matrix(train_val, n_users, n_items, 0.0)
    seen_tv = seen_dict(mat_tv_bin)
    pop = PopularityRecommender().fit(mat_tv_bin)
    als = ALSRecommender(factors=best["factors"], regularization=REG, iterations=iters)
    als.fit(to_confidence_matrix(train_val, n_users, n_items, best["alpha"]))
    results_test = [
        {"modelo": "popularidade", **evaluate(pop, test_s, seen_tv, n_items, K)},
        {"modelo": "als", "factors": best["factors"], "alpha": best["alpha"],
         **evaluate(als, test_s, seen_tv, n_items, K)},
    ]
    for r in results_test: print("TESTE", r)

    out = {"validacao": results_val, "teste": results_test, "k": K}
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).resolve().parent)
    data = pd.read_parquet("data/processed/interactions.parquet")
    run(data, out_path="ri_outputs/resultados_recomendador.json")
