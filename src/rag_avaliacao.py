"""
Infraestrutura da avaliação do RAG (Etapa 3). O que é "boa resposta" (critérios e perguntas),
escrita ANTES de rodar, em avaliacao/criterios.md e avaliacao/perguntas.json, e COMMITADA antes da execução:
o runner confere isso e registra o hash do commit nos resultados.
"""
import csv
import json
import subprocess
from pathlib import Path

PASTA = Path("avaliacao")
MIN_PERGUNTAS = 15
COLUNAS_JULGAMENTO = ["rag_correta", "rag_fundamentada", "rag_sem_invencao",
                      "base_correta", "base_fundamentada", "base_sem_invencao"]
TIPOS = ("com_evidencia", "sem_evidencia")

MODELO_CRITERIOS = """# Critérios de avaliação do RAG (definidos ANTES de rodar)

## O que é uma resposta CORRETA

## O que é uma resposta FUNDAMENTADA no corpus

## O que é INVENÇÃO

## Como julgar (escala e regras de desempate)

## Como escolhi as perguntas

"""

MODELO_PERGUNTAS = [
    {"exemplo": True, "id": "EX", "tipo": "com_evidencia",
     "pergunta": "(exemplo, será ignorado) Qual livro fala de ...?",
     "referencia": "(opcional) livros ou fatos que tornam a resposta correta; deixe a sua anotação aqui"},
]


CAMINHOS_CONGELADOS = (str(PASTA), "src/rag.py", "config_p3.json")   # critérios, perguntas, prompt/RAG e limiar


def checar_git(caminhos=CAMINHOS_CONGELADOS):
    """(ok, hash_do_commit, mensagem). ok só se tudo isso está no git, sem alterações nem arquivos novos:
    o prompt (src/rag.py) e o limiar também ficam congelados antes de ver as respostas da avaliação."""
    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8")
    try:
        if git("rev-parse", "--is-inside-work-tree").stdout.strip() != "true":
            return False, None, "esta pasta não é um repositório git"
        sujo = git("status", "--porcelain", "--", *caminhos).stdout.strip()
        if sujo:
            return False, None, f"há alterações não commitadas:\n{sujo}"
        h = git("log", "-1", "--format=%H", "--", *caminhos).stdout.strip()
        if not h:
            return False, None, f"{', '.join(caminhos)} ainda sem nenhum commit"
        return True, h, "ok"
    except FileNotFoundError:
        return False, None, "git não encontrado"


def ler_perguntas(caminho=PASTA / "perguntas.json"):
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    qs = [d for d in dados if not d.get("exemplo")]
    ids = [q["id"] for q in qs]
    if len(set(ids)) != len(ids):
        raise ValueError("ids de pergunta repetidos")
    for q in qs:
        if q.get("tipo") not in TIPOS or not str(q.get("pergunta", "")).strip():
            raise ValueError(f"pergunta {q.get('id')}: precisa de 'pergunta' e 'tipo' em {TIPOS}")
    return qs


def gerar_csv(resultados, caminho):
    """CSV (; e UTF-8 com BOM, abre no Excel em português) para VOCÊ preencher 0/1 nas colunas de julgamento."""
    cab = ["id", "tipo", "pergunta", "referencia", "resposta_rag", "recusou_rag", "citacoes_rag",
           "resposta_base"] + COLUNAS_JULGAMENTO + ["observacao"]
    with open(caminho, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(cab)
        for r in resultados:
            rag = r["rag"]
            w.writerow([r["id"], r["tipo"], r["pergunta"], r.get("referencia", ""), rag["resposta"],
                        int(rag["recusou"]), ",".join(map(str, rag["citacoes"])), r["base"]["resposta"]]
                       + [""] * len(COLUNAS_JULGAMENTO) + [""])


def resumir(caminho):
    """Lê o CSV julgado e devolve {grupo: {coluna: (acertos, preenchidos)}} para todos, com_ e sem_evidencia."""
    with open(caminho, newline="", encoding="utf-8-sig") as f:
        linhas = list(csv.DictReader(f, delimiter=";"))
    out = {}
    for nome, filtro in (("todas", lambda r: True), ("com_evidencia", lambda r: r["tipo"] == "com_evidencia"),
                         ("sem_evidencia", lambda r: r["tipo"] == "sem_evidencia")):
        grupo = [r for r in linhas if filtro(r)]
        out[nome] = {"n": len(grupo)}
        for c in COLUNAS_JULGAMENTO:
            vals = [r[c].strip() for r in grupo if r[c].strip() != ""]
            for v in vals:
                if v not in ("0", "1"):
                    raise ValueError(f"valor inválido {v!r} em {c}: use 0 ou 1")
            out[nome][c] = (sum(v == "1" for v in vals), len(vals))
    return out


def gerar_trechos_md(resultados, acervo, caminho):
    """
    Arquivo de apoio para JULGAR: para cada pergunta, as duas respostas e os trechos recuperados, separando
    o que o modelo RECEBEU (título + até 500 caracteres da sinopse) do RESTANTE da sinopse (só existe no corpus).
    Serve para aplicar os critérios: 'fundamentada' olha o recebido; 'invenção' olha a sinopse completa.
    """
    linhas = ["# Trechos usados em cada resposta (apoio ao julgamento)\n",
              "**Recebido** = o que o modelo viu (título + até 500 caracteres da sinopse). "
              "**Restante** = o resto da sinopse, que ele não viu. ✓ = trecho citado na resposta.\n"]
    for r in resultados:
        rag = r["rag"]
        linhas += [f"\n## {r['id']} ({r['tipo']}): {r['pergunta']}\n",
                   f"**RAG:** {rag['resposta']}\n", f"**Sem recuperação:** {r['base']['resposta']}\n"]
        if rag.get("recusa_pelo_portao"):
            linhas.append("_(recusa pelo portão de evidência: o modelo de resposta não foi chamado)_\n")
        for i, p in enumerate(rag["passagens"], 1):
            completo = acervo.descricao(p["book_id"], 10 ** 9)
            recebido = acervo.descricao(p["book_id"])
            corte = recebido[:-1] if recebido.endswith("…") else recebido
            restante = completo[len(corte):].strip() if recebido.endswith("…") else ""
            marca = "✓ " if i in rag["citacoes"] else ""
            linhas.append(f"- **[{i}] {marca}{p['titulo']}**\n  - Recebido: {recebido or '(sem sinopse)'}\n"
                          f"  - Restante: {restante or '(nada: a sinopse coube inteira)'}\n")
    Path(caminho).write_text("\n".join(linhas), encoding="utf-8")