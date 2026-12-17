"""
Teste de viabilidade de hardware para o Etapa 3 (RAG local). NÃO faz parte do sistema final.

"""
import os
import sys
import time
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
sys.path.append(os.getcwd())

EMB_MODEL = "intfloat/multilingual-e5-small"     # multilíngue (perguntas em PT, descrições em EN)
GGUF = {
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    "3b":   ("Qwen/Qwen2.5-3B-Instruct-GGUF",   "qwen2.5-3b-instruct-q4_k_m.gguf"),
}


def ram_usada_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except Exception:
        return float("nan")


def bench_embeddings(n=300):
    from sentence_transformers import SentenceTransformer
    from src.data_loading import load_corpus
    books = load_corpus()
    textos = books["description"].sample(n, random_state=0).tolist()
    print(f"Carregando {EMB_MODEL} (a primeira vez baixa o modelo, ~470 MB)...")
    model = SentenceTransformer(EMB_MODEL, device="cpu")
    model.max_seq_length = 128
    textos = ["passage: " + t for t in textos]
    model.encode(textos[:16], batch_size=16)                    # aquecimento
    t0 = time.time()
    model.encode(textos, batch_size=32)
    dt = time.time() - t0
    vel = n / dt
    print(f"\nEmbeddings: {vel:.1f} docs/s  ({dt:.1f}s para {n} docs, max 128 tokens)")
    for total in (295_311, 100_000, 50_000, 20_000):
        print(f"  tempo estimado para {total:>7,} docs: {total / vel / 3600:.2f} h")
    print(f"  RAM do processo: {ram_usada_gb():.1f} GB")


def bench_llm(tam):
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama
    repo, arq = GGUF[tam]
    print(f"Baixando/abrindo {repo}/{arq} ...")
    caminho = hf_hub_download(repo_id=repo, filename=arq)
    t0 = time.time()
    llm = Llama(model_path=caminho, n_ctx=2048, n_threads=4, verbose=False)
    print(f"Modelo carregado em {time.time() - t0:.1f}s | RAM do processo: {ram_usada_gb():.1f} GB")
    contexto = ("[1] The Notebook: Noah and Allie fall in love one summer in a small coastal town, "
                "but class differences pull them apart for years.\n"
                "[2] Me Before You: A small-town girl becomes the caregiver of a wealthy, paralysed man.")
    msgs = [
        {"role": "system", "content": "Responda em português, usando apenas o contexto. Cite a fonte como [n]. "
                                      "Se o contexto não tiver a resposta, diga que não encontrou evidência."},
        {"role": "user", "content": f"Contexto:\n{contexto}\n\nPergunta: Qual livro trata de um amor de verão numa cidade pequena?"},
    ]
    t0 = time.time()
    out = llm.create_chat_completion(messages=msgs, max_tokens=120, temperature=0.0)
    dt = time.time() - t0
    n_tok = out["usage"]["completion_tokens"]
    print(f"\nResposta ({n_tok} tokens em {dt:.1f}s = {n_tok / dt:.1f} tokens/s):")
    print(out["choices"][0]["message"]["content"])
    print(f"RAM do processo: {ram_usada_gb():.1f} GB")


def bench_ollama(modelo, host="http://localhost:11434"):
    """Mede tokens/s de um modelo servido pelo Ollama (API HTTP local, sem dependências extras)."""
    import json
    import urllib.request
    contexto = ("[1] The Notebook: Noah and Allie fall in love one summer in a small coastal town, "
                "but class differences pull them apart for years.\n"
                "[2] Me Before You: A small-town girl becomes the caregiver of a wealthy, paralysed man.")
    corpo = {
        "model": modelo, "stream": False, "options": {"temperature": 0.0, "num_predict": 120, "num_ctx": 2048},
        "messages": [
            {"role": "system", "content": "Responda em português, usando apenas o contexto. Cite a fonte como [n]. "
                                          "Se o contexto não tiver a resposta, diga que não encontrou evidência."},
            {"role": "user", "content": f"Contexto:\n{contexto}\n\nPergunta: Qual livro trata de um amor de verão numa cidade pequena?"},
        ],
    }
    req = urllib.request.Request(host + "/api/chat", data=json.dumps(corpo).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    dt = time.time() - t0
    n_tok = out.get("eval_count", 0)
    ev = out.get("eval_duration", 1) / 1e9
    print(f"\nTempo total {dt:.1f}s (carga do modelo {out.get('load_duration', 0) / 1e9:.1f}s)")
    print(f"Geração: {n_tok} tokens em {ev:.1f}s = {n_tok / ev:.1f} tokens/s")
    print("Resposta:")
    print(out["message"]["content"])


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "ollama":
        bench_ollama(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "llm":
        bench_llm(sys.argv[2])
    else:
        bench_embeddings()