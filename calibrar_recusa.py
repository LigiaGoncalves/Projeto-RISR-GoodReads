"""
Calibra o PORTÃO DE EVIDÊNCIA do RAG: abaixo de que cosseno (melhor trecho denso) o sistema recusa sem chamar o modelo.

Compara o melhor cosseno de perguntas DENTRO do escopo do corpus com perguntas FORA do escopo. Não usa o LLM
(rápido). 

"""
import argparse
import json
import os
import sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
sys.path.append(os.getcwd())

import numpy as np

from src.sistema import CONFIG, ler_config, Sistema

DENTRO = [
    "Qual livro fala de um amor de verão numa cidade pequena?",
    "Existe algum livro de poesia sobre luto e perda?",
    "Quais romances têm inimigos que se apaixonam?",
    "Recomende livros de poemas sobre a natureza.",
    "Qual romance histórico tem um duque como protagonista?",
    "Há algum livro sobre casamento arranjado?",
    "Quais livros tratam de amor proibido?",
    "Algum livro de poesia sobre saudade e amor distante?",
    "Que romance se passa na Escócia medieval?",
    "Livros sobre recomeçar a vida amorosa depois de ficar viúva?",
    "Poesia contemporânea sobre ansiedade e saúde mental?",
    "Romance sobre um bilionário e sua assistente?",
]

DENTRO_ESTILO_USUARIA = [
    "Livros sobre uma segunda chance no amor?",
    "Livros sobre amigos para amantes?",
    "Existem livros sobre casamentos em crise?",
    "Livros sobre poemas classicos?",
]
FORA_ESTILO_USUARIA = [
    "Receitas de macarrão?",
    "Receitas sobre hamburguer?",
    "Ganhador da Copa do Mundo de 2026?",
    "Qual a Capitão do Japão?",
]
FORA_DIFICIL = [      # parecem de livros, mas provavelmente fora do corpus (romance + poesia)
    "Qual é o enredo de Harry Potter e a Pedra Filosofal?",
    "Resuma o livro Sapiens, de Yuval Harari.",
    "Quais são os principais conceitos de Clean Code?",
]
FORA_TOTAL = [
    "Qual é a capital da França?",
    "Como faço um bolo de cenoura?",
    "Quem ganhou a Copa do Mundo de 2018?",
    "Como instalo o Python no Windows?",
    "Qual é a fórmula química da água?",
    "Vai chover amanhã em São Paulo?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gravar", type=float, default=None)
    args = ap.parse_args()
    if args.gravar is not None:
        cfg = ler_config(); cfg["limiar_denso"] = args.gravar
        CONFIG.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"[salvo] {CONFIG}: limiar_denso = {args.gravar}")
        return

    sis = Sistema()
    rag = sis.rag
    grupos = {"DENTRO do escopo": DENTRO + DENTRO_ESTILO_USUARIA, "FORA (difícil)": FORA_DIFICIL,
              "FORA (total)": FORA_TOTAL + FORA_ESTILO_USUARIA}
    print("Cosseno denso do melhor trecho: [filtrado = o que o portão usa | bruto = sem o filtro de alfabeto]")
    melhores = {}
    for nome, qs in grupos.items():
        print(f"\n{nome}")
        vs = []
        for q in qs:
            filtrado = rag.melhor_similaridade(q)
            bruto = float(sis.dense.search(q, k=1)[1][0])
            vs.append(filtrado)
            print(f"   {filtrado:.3f} | {bruto:.3f}  {q}")
        melhores[nome] = np.array(vs)
    dentro = melhores["DENTRO do escopo"]
    fora = np.concatenate([melhores["FORA (difícil)"], melhores["FORA (total)"]])
    print(f"\nDentro: mín {dentro.min():.3f} | mediana {np.median(dentro):.3f} | máx {dentro.max():.3f}")
    print(f"Fora:   mín {fora.min():.3f} | mediana {np.median(fora):.3f} | máx {fora.max():.3f}")
    melhor = max(np.unique(np.concatenate([dentro, fora])),
                 key=lambda t: ((dentro >= t).mean() + (fora < t).mean()) / 2)
    print(f"Limiar que maximiza a acurácia balanceada nestas perguntas: {melhor:.3f} "
          f"(aceita {(dentro >= melhor).sum()}/{len(dentro)} de dentro; recusa {(fora < melhor).sum()}/{len(fora)} de fora)")
    print("Os valores têm 3 casas: ao gravar, use um número um pouco abaixo do sugerido (folga contra arredondamento).")
    print("Se as faixas se sobrepõem, nenhum limiar separa tudo: o portão deixa passar alguns casos e o modelo "
          "fica como segunda linha de defesa. Para ser conservador, escolha um valor um pouco abaixo do menor 'Dentro'.")
    print("Para gravar:  python calibrar_recusa.py --gravar <valor>")


if __name__ == "__main__":
    main()