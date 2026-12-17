"""
Interface única do Etapa 3 (linha de comando): busca, recomendação e perguntas (RAG) no mesmo programa.

  python cli.py                         modo interativo (carrega tudo uma vez; ideal para a demonstração)
  python cli.py buscar "heartbreak" --usuario ID
  python cli.py recomendar --usuario ID
  python cli.py perguntar "Qual livro fala de amor de verão?"

Comandos no modo interativo:
  buscar <consulta em inglês>     BM25; com usuário ativo, mostra também a lista personalizada pelo ALS
  recomendar [k]                  recomendações ALS para o usuário ativo (sem usuário: popularidade, partida a frio)
  perguntar <pergunta>            RAG em português com citação e recusa sem evidência
  trechos [n]                     mostra a sinopse dos trechos recuperados na última pergunta (ou só o trecho n)
  sinopse <n>                     mostra a sinopse COMPLETA do resultado n da última busca (para conferir se há evidência)
  usuario <id>|nenhum             define o usuário ativo      |  usuarios   lista usuários de demonstração
  lam <0..1>                      peso do ALS na personalização |  ajuda | sair

Tudo roda localmente (Ollama em localhost); nenhum dado é enviado a serviços externos.
"""
import argparse
import os
import shlex
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.chdir(Path(__file__).resolve().parent)
    sys.path.append(os.getcwd())

K = 10


def _seta(pos_busca, pos_pers):
    return "=" if pos_busca == pos_pers else ("▲" if pos_busca > pos_pers else "▼")


def cmd_buscar(sis, estado, consulta, k=K):
    from src.personalizacao import candidatos, personalizar
    if not consulta.strip():
        return print("Uso: buscar <consulta em inglês>")
    cands = candidatos(sis.index, consulta, sis.chaves, pool=100)
    if cands.empty:
        return print("Nenhum resultado para essa consulta (o índice do Buscador é em inglês).")
    estado["ultima_busca"] = [int(b) for b in cands["book_id"].head(k)]
    print("Busca SEM personalização (BM25):")
    for i, b in enumerate(cands["book_id"].head(k), 1):
        print(f"  {i:2d}. {sis.titulo(b)}")
    u = estado.get("usuario")
    if u:
        df = personalizar(cands, sis.store, u, estado.get("lam", 0.5))
        print(f"\nPersonalizada para o usuário {u[:8]}… (lam={estado.get('lam', 0.5)}):")
        for r in df.head(k).itertuples():
            print(f"  {r.pos_pers:2d}. {sis.titulo(r.book_id)}   [{_seta(r.pos_busca, r.pos_pers)} era #{r.pos_busca}]")
    else:
        print("\n(sem usuário ativo: use 'usuario <id>' para ver a busca personalizada)")


def cmd_recomendar(sis, estado, k=K):
    u = estado.get("usuario")
    if not u:
        print("Sem usuário ativo (partida a frio): popularidade, igual para todos.")
        for i, b in enumerate(sis.contagens.index[:k], 1):
            print(f"  {i:2d}. {sis.titulo(b)}")
        return
    ids, sc = sis.store.recomendar(u, k=k)
    print(f"Recomendações ALS para o usuário {u[:8]}…:")
    for i, (b, s) in enumerate(zip(ids, sc), 1):
        print(f"  {i:2d}. {sis.titulo(b)}   (score {s:.2f})")


def cmd_perguntar(sis, estado, pergunta):
    if not pergunta.strip():
        return print("Uso: perguntar <pergunta>")
    r = sis.rag.perguntar(pergunta)
    estado["ultima"] = r
    print(f"\n{r['resposta']}\n")
    if r["recusa_pelo_portao"]:
        print(f"[recusa pelo portão de evidência: melhor similaridade {r['melhor_sim_denso']:.3f} abaixo do limiar]")
    elif r["recusou"]:
        print("[o modelo recusou: os trechos não bastavam]")
    if r["sem_citacao"]:
        print("[atenção: a resposta não citou nenhum trecho]")
    if r["citacoes_invalidas"]:
        print(f"[atenção: citações inexistentes {r['citacoes_invalidas']}]")
    print(f"Busca BM25 feita com: {r['consulta_bm25']!r}")
    print(f"Melhor similaridade densa: {r['melhor_sim_denso']:.3f} | tokens do prompt: {r.get('tokens_prompt', 0)} "
          f"| tempo do modelo: {r.get('seg_total', 0.0):.1f}s")
    print("Trechos recuperados (✓ = citado na resposta; bm25#/denso# = posição em cada lista, - = fora dela):")
    for i, p in enumerate(r["passagens"], 1):
        rb, rd = p.get("rank_bm25") or "-", p.get("rank_denso") or "-"
        print(f"  [{i}] {'✓' if i in r['citacoes'] else ' '} {p['titulo']}   (bm25#{rb} denso#{rd})")


def cmd_trechos(sis, estado, n=None):
    r = estado.get("ultima")
    if not r:
        return print("Ainda não há pergunta anterior. Use 'perguntar' primeiro.")
    for i, p in enumerate(r["passagens"], 1):
        if n and i != n:
            continue
        print(f"[{i}] {p['titulo']}\n    {sis.acervo.descricao(p['book_id'], 500)}\n")


def cmd_sinopse(sis, estado, n):
    lista = estado.get("ultima_busca")
    if not lista:
        return print("Faça uma 'buscar' antes.")
    if not n or not 1 <= n <= len(lista):
        return print(f"Uso: sinopse <n>, com n de 1 a {len(lista)}.")
    b = lista[n - 1]
    print(f"[{n}] {sis.titulo(b)}\n{sis.acervo.descricao(b, 10 ** 9) or '(sem sinopse)'}")


def cmd_usuarios(sis, n=8):
    for u in sis.store.user_ids[:n]:
        ids, _ = sis.store.historico(u)
        pct = f", {sum(int(b) in sis.poesia for b in ids) / len(ids):.0%} poesia" if sis.poesia is not None else ""
        print(f"  {u}  ({len(ids)} livros{pct})")
    print("  (use 'python personalizacao_demo.py --perfil' para ver perfis mais detalhados)")


def _sem_aspas(texto):
    """No modo interativo as aspas digitadas (perguntar "...") não fazem parte da pergunta."""
    texto = texto.strip()
    while len(texto) >= 2 and texto[0] in "\"'“”‘’" and texto[-1] in "\"'“”‘’":
        texto = texto[1:-1].strip()
    return texto


def executar(sis, estado, linha):
    """Executa uma linha de comando. Devolve False para encerrar."""
    linha = linha.strip()
    if not linha:
        return True
    cmd, _, resto = linha.partition(" ")
    cmd, resto = cmd.lower(), _sem_aspas(resto)
    try:
        if cmd in ("sair", "exit", "quit"):
            return False
        elif cmd == "ajuda":
            print(__doc__)
        elif cmd == "buscar":
            cmd_buscar(sis, estado, resto)
        elif cmd == "recomendar":
            cmd_recomendar(sis, estado, int(resto) if resto.isdigit() else K)
        elif cmd == "perguntar":
            cmd_perguntar(sis, estado, resto)
        elif cmd == "trechos":
            cmd_trechos(sis, estado, int(resto) if resto.isdigit() else None)
        elif cmd == "sinopse":
            cmd_sinopse(sis, estado, int(resto) if resto.isdigit() else None)
        elif cmd == "usuarios":
            cmd_usuarios(sis)
        elif cmd == "usuario":
            if resto.lower() in ("", "nenhum"):
                estado["usuario"] = None; print("Usuário ativo: nenhum")
            elif sis.store.tem_usuario(resto):
                estado["usuario"] = resto; print(f"Usuário ativo: {resto}")
            else:
                print("Usuário não encontrado entre os de demonstração (veja 'usuarios').")
        elif cmd == "lam":
            v = float(resto)
            if not 0 <= v <= 1:
                raise ValueError
            estado["lam"] = v; print(f"lam = {v}")
        else:
            print(f"Comando desconhecido: {cmd!r}. Digite 'ajuda'.")
    except ValueError:
        print("Argumento inválido. Digite 'ajuda'.")
    except RuntimeError as e:          # ex.: Ollama fechado
        print(f"Erro: {e}")
    return True


def main():
    from src.sistema import Sistema
    ap = argparse.ArgumentParser(description="Interface única: busca, recomendação e RAG")
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("buscar"); b.add_argument("consulta"); b.add_argument("--usuario"); b.add_argument("--lam", type=float, default=None)
    r = sub.add_parser("recomendar"); r.add_argument("--usuario"); r.add_argument("-k", type=int, default=K)
    p = sub.add_parser("perguntar"); p.add_argument("pergunta")
    a = ap.parse_args()

    sis = Sistema()
    estado = {"usuario": None, "lam": sis.config.get("lam", 0.5)}
    if a.cmd:
        if getattr(a, "usuario", None):
            if not sis.store.tem_usuario(a.usuario):
                sys.exit("Usuário não encontrado entre os de demonstração.")
            estado["usuario"] = a.usuario
        if getattr(a, "lam", None) is not None:
            estado["lam"] = a.lam
        if a.cmd == "buscar":
            cmd_buscar(sis, estado, a.consulta)
        elif a.cmd == "recomendar":
            cmd_recomendar(sis, estado, a.k)
        else:
            cmd_perguntar(sis, estado, a.pergunta)
        return
    print("Sistema integrado (busca + recomendação + RAG). Digite 'ajuda' para os comandos, 'sair' para encerrar.")
    while True:
        try:
            if not executar(sis, estado, input("\n> ")):
                break
        except (EOFError, KeyboardInterrupt):
            break


if __name__ == "__main__":
    main()