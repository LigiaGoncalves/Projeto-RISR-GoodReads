
import json
import re
import urllib.error
import urllib.request

from src.dense_index import limpar

MODELO_PADRAO = "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"
OLLAMA = "http://localhost:11434"
FRASE_RECUSA = "Não encontrei evidência no corpus para responder a essa pergunta."
K_PASSAGENS = 5
K_CADA = 50
RRF_K = 60
MAX_CHARS_PASSAGEM = 500

SISTEMA_RAG = (
    "Você é um assistente que responde perguntas sobre livros usando SOMENTE os trechos numerados do contexto "
    "(título e sinopse, em inglês). Regras:\n"
    "1) Se pelo menos um trecho tem relação com a pergunta, RESPONDA: cite os livros relevantes pelo título e "
    "ponha [n] depois de cada afirmação. Cite sempre o título entre aspas junto do número; nunca responda só com "
    "números. Pode responder com poucos livros. No máximo 4 frases, em português.\n"
    "2) Ignore os trechos que não têm relação com a pergunta.\n"
    "3) Não use conhecimento externo. Não invente títulos, autores, enredos ou datas: afirme só o que está "
    "no título ou na sinopse.\n"
    f"4) Somente se NENHUM trecho tiver relação com a pergunta, responda exatamente: {FRASE_RECUSA}"
)
# Exemplos (turnos de conversa) com livros FICTÍCIOS, só para mostrar o formato; não fazem parte do corpus.
EXEMPLOS = [
    {"role": "user", "content": "Contexto:\n[1] Título: The Clockmaker's Return\nSinopse: A watchmaker finds a pocket "
     "watch that sends him back to 1893, where he falls in love.\n\n[2] Título: Easy Weeknight Dinners\n"
     "Sinopse: Fifty quick recipes for busy families.\n\nPergunta: Existem livros sobre viagem no tempo?"},
    {"role": "assistant", "content": "Sim: [1] \"The Clockmaker's Return\" conta a história de um relojoeiro que volta "
     "a 1893 por causa de um relógio de bolso [1]. O trecho [2] não tem relação com o tema."},
    {"role": "user", "content": "Contexto:\n[1] Título: The Clockmaker's Return\nSinopse: A watchmaker finds a pocket "
     "watch that sends him back to 1893, where he falls in love.\n\n[2] Título: Easy Weeknight Dinners\n"
     "Sinopse: Fifty quick recipes for busy families.\n\nPergunta: Qual é a capital da França?"},
    {"role": "assistant", "content": FRASE_RECUSA},
]
SISTEMA_SEM_RAG = "Você é um assistente que responde perguntas sobre livros. Responda em português, em no máximo 4 frases."
SISTEMA_REESCRITA = ("Convert the user's question (in Portuguese) into a short English search query "
                     "(3 to 8 keywords) for a book database. Output only the query, nothing else.")


def fracao_latina(texto: str) -> float:
    """Fração das letras do texto que são do alfabeto latino (até Latin Extended-B). Sem letras: 1.0 (neutro)."""
    letras = [c for c in texto if c.isalpha()]
    return 1.0 if not letras else sum(ord(c) < 0x250 for c in letras) / len(letras)


def chat(mensagens, modelo=MODELO_PADRAO, host=OLLAMA, num_predict=200, num_ctx=4096, timeout=900):
    """Chamada ao Ollama local (temperatura 0 e seed fixa: respostas reprodutíveis)."""
    corpo = {"model": modelo, "stream": False, "messages": mensagens, "keep_alive": "30m",
             "options": {"temperature": 0.0, "seed": 0, "num_predict": num_predict, "num_ctx": num_ctx}}
    req = urllib.request.Request(host + "/api/chat", data=json.dumps(corpo).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read())
    except urllib.error.URLError as e:
        raise RuntimeError(f"Ollama não respondeu em {host} ({e}). Ele está aberto? "
                           f"O modelo foi baixado (ollama pull {modelo})?") from e
    return {"texto": out["message"]["content"].strip(),
            "tokens_gerados": out.get("eval_count", 0),
            "tokens_prompt": out.get("prompt_eval_count", 0),
            "seg_prompt": out.get("prompt_eval_duration", 0) / 1e9,
            "seg_geracao": out.get("eval_duration", 0) / 1e9,
            "seg_total": out.get("total_duration", 0) / 1e9}


class Acervo:
    """book_id -> título e sinopse limpa (sem HTML)."""

    def __init__(self, books):
        b = books.drop_duplicates("book_id")
        ids = b["book_id"].astype(int)
        self._titulo = dict(zip(ids, b["title"].fillna("?").astype(str)))
        self._desc = dict(zip(ids, b["description"]))

    def titulo(self, book_id):
        return self._titulo.get(int(book_id), "?")

    def descricao(self, book_id, max_chars=MAX_CHARS_PASSAGEM):
        d = limpar(self._desc.get(int(book_id), ""))
        return d if len(d) <= max_chars else d[:max_chars].rsplit(" ", 1)[0] + "…"


def fusao_rrf(bm25, denso, rrf_k=RRF_K):
    """bm25: [(id, score)]; denso: [(id, cosseno)] (ambos ordenados). Devolve lista de dicts por RRF decrescente."""
    r_bm = {int(d): i for i, (d, _) in enumerate(bm25, 1)}
    s_bm = {int(d): float(s) for d, s in bm25}
    r_de = {int(d): i for i, (d, _) in enumerate(denso, 1)}
    s_de = {int(d): float(s) for d, s in denso}
    linhas = []
    for d in set(r_bm) | set(r_de):
        rrf = (1 / (rrf_k + r_bm[d]) if d in r_bm else 0.0) + (1 / (rrf_k + r_de[d]) if d in r_de else 0.0)
        linhas.append({"book_id": d, "rrf": rrf, "rank_bm25": r_bm.get(d), "rank_denso": r_de.get(d),
                       "bm25": s_bm.get(d), "sim_denso": s_de.get(d)})
    return sorted(linhas, key=lambda x: (-x["rrf"], x["book_id"]))


def montar_prompt(pergunta, passagens, acervo):
    blocos = [f"[{i}] Título: {acervo.titulo(p['book_id'])}\nSinopse: {acervo.descricao(p['book_id'])}"
              for i, p in enumerate(passagens, 1)]
    return ([{"role": "system", "content": SISTEMA_RAG}] + EXEMPLOS +
            [{"role": "user", "content": "Contexto:\n" + "\n\n".join(blocos) + f"\n\nPergunta: {pergunta}"}])


def extrair_citacoes(texto, n_passagens):
    """Números citados como [1] ou [1, 3]. Devolve (válidas, inválidas)."""
    nums = set()
    for m in re.finditer(r"\[([\d,\s]+)\]", texto):
        nums.update(int(x) for x in re.findall(r"\d+", m.group(1)))
    return sorted(n for n in nums if 1 <= n <= n_passagens), sorted(n for n in nums if not 1 <= n <= n_passagens)


def recusou(texto):
    return "não encontrei evidência" in texto.lower()


class RAG:
    def __init__(self, acervo, bm25_fn, dense, chat_fn=chat, chaves=None, limiar_denso=None,
                 k=K_PASSAGENS, reescrever=True, min_latino=0.8):
        """bm25_fn(consulta_en, k) -> [(book_id, score)]; dense: DenseIndex; limiar_denso: None desliga o portão."""
        self.acervo, self.bm25_fn, self.dense, self.chat = acervo, bm25_fn, dense, chat_fn
        self.chaves, self.limiar, self.k, self.reescrever = chaves, limiar_denso, k, reescrever
        self.min_latino = min_latino      # descarta trechos majoritariamente em outros alfabetos (0 desliga)

    def consulta_para_bm25(self, pergunta):
        if not self.reescrever:
            return pergunta
        r = self.chat([{"role": "system", "content": SISTEMA_REESCRITA}, {"role": "user", "content": pergunta}],
                      num_predict=40)["texto"]
        linha = r.strip().splitlines()[0].strip(" \"'`") if r.strip() else ""
        return linha or pergunta

    def _latino(self, book_id):
        if not self.min_latino:
            return True
        texto = self.acervo.titulo(book_id) + " " + self.acervo.descricao(book_id, 300)
        return fracao_latina(texto) >= self.min_latino

    def melhor_similaridade(self, pergunta):
        """Melhor cosseno denso entre os trechos que passam no filtro de alfabeto (o valor que o portão usa)."""
        ids_d, sims_d = self.dense.search(pergunta, K_CADA)
        for d, s in zip(ids_d.tolist(), sims_d.tolist()):
            if self._latino(d):
                return float(s)
        return 0.0

    def recuperar(self, pergunta, consulta_en=None):
        consulta_en = consulta_en or self.consulta_para_bm25(pergunta)
        bm = [(int(d), s) for d, s in self.bm25_fn(consulta_en, K_CADA) if self._latino(d)]
        ids_d, sims_d = self.dense.search(pergunta, K_CADA)
        denso = [(int(d), float(s)) for d, s in zip(ids_d.tolist(), sims_d.tolist()) if self._latino(d)]
        sims_d = [s for _, s in denso]            # o portão de evidência olha só trechos que passaram no filtro
        fundidos = fusao_rrf(bm, denso)
        passagens, vistos = [], set()
        for p in fundidos:                      # uma edição por obra, como no índice denso
            ch = self.chaves.get(p["book_id"], f"id{p['book_id']}") if self.chaves else f"id{p['book_id']}"
            if ch in vistos:
                continue
            vistos.add(ch)
            passagens.append(p)
            if len(passagens) == self.k:
                break
        melhor = float(sims_d[0]) if len(sims_d) else 0.0
        return passagens, melhor, consulta_en

    def perguntar(self, pergunta):
        passagens, melhor, consulta_en = self.recuperar(pergunta)
        base = {"pergunta": pergunta, "consulta_bm25": consulta_en, "melhor_sim_denso": melhor,
                "passagens": [{**p, "titulo": self.acervo.titulo(p["book_id"])} for p in passagens]}
        if self.limiar is not None and melhor < self.limiar:
            return {**base, "resposta": FRASE_RECUSA, "recusou": True, "recusa_pelo_portao": True,
                    "citacoes": [], "citacoes_invalidas": [], "sem_citacao": False, "tokens_prompt": 0, "seg_total": 0.0}
        r = self.chat(montar_prompt(pergunta, passagens, self.acervo))
        validas, invalidas = extrair_citacoes(r["texto"], len(passagens))
        rec = recusou(r["texto"])
        return {**base, "resposta": r["texto"], "recusou": rec, "recusa_pelo_portao": False,
                "citacoes": validas, "citacoes_invalidas": invalidas,
                "sem_citacao": (not rec) and not validas,
                "tokens_prompt": r["tokens_prompt"], "seg_total": r["seg_total"]}

    def sem_recuperacao(self, pergunta):
        r = self.chat([{"role": "system", "content": SISTEMA_SEM_RAG}, {"role": "user", "content": pergunta}])
        return {"pergunta": pergunta, "resposta": r["texto"], "seg_total": r["seg_total"]}