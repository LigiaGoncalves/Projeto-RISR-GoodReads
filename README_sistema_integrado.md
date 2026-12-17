# Etapa 3 — Busca, recomendação e RAG em uma interface única

Domínio: Goodreads (UCSD Book Graph), gêneros **Romance** e **Poetry**.
Disciplina: Recuperação de Informação e Sistemas de Recomendação (PUC Minas).

Este projeto integra os dois anteriores (buscador e recomendador) em uma interface de linha de comando e acrescenta um assistente de perguntas e respostas com **RAG** (recuperação + geração) que roda **100% localmente**.

---

## 1. Visão geral e arquitetura

### 1.1 Componentes e fluxo geral

```mermaid
flowchart TD
    U["Usuária"] --> CLI["cli.py<br/>REPL e subcomandos"]
    CLI --> SIS["src/sistema.py<br/>carrega os módulos sob demanda"]

    subgraph P1["Projeto 1 — Busca"]
        IDX["Índice invertido + BM25<br/>295.311 livros em inglês"]
    end

    subgraph P2["Projeto 2 — Recomendação"]
        ALS["ALS implícito, 256 fatores<br/>als_p3.pkl, 3.000 usuários de demonstração"]
    end

    subgraph P3A["Projeto 3 — Personalização"]
        POOL["Pool BM25<br/>100 candidatos"]
        FUS["Fusão min-max<br/>final = (1-λ)·BM25 + λ·ALS"]
        POOL --> FUS
    end

    subgraph P3B["Projeto 3 — RAG"]
        RAG["src/rag.py<br/>detalhado em 1.2"]
    end

    SIS -- "buscar" --> IDX
    IDX --> POOL
    ALS -- "usuario ativo" --> FUS
    SIS -- "recomendar" --> ALS
    SIS -- "perguntar" --> RAG
    IDX --> RAG
    FUS --> OUT["Lista final de livros"]
    ALS --> OUT
    RAG --> ANS["Resposta em português<br/>com citações [n] ou recusa"]
```

### 1.2 Pipeline do RAG

```mermaid
flowchart LR
    Q["Pergunta em português"] --> RW["Reescrita PT→EN<br/>(Qwen2.5-3B, 3 a 8 palavras)"]
    RW --> B["BM25<br/>corpus inteiro, top 50"]
    Q --> D["Denso: multilingual-e5-small<br/>100 mil livros, top 50"]
    B --> F["Fusão RRF (k=60)"]
    D --> F
    F --> T["Top 5 passagens<br/>título + 500 caracteres"]
    D --> G{"Portão de evidência<br/>cosseno top-1 ≥ limiar?"}
    G -- "não" --> R["Recusa fixa<br/>(modelo não é chamado)"]
    G -- "sim" --> L["LLM local via Ollama<br/>Qwen2.5-3B Q4_K_M<br/>temperatura 0, seed 0"]
    T --> L
    L --> V["Verificação de citações [n]"]
    V --> A["Resposta fundamentada<br/>ou recusa do modelo"]
```

Duas linhas de defesa contra resposta sem evidência: (1) o **portão** barra antes de chamar o modelo; (2) o **prompt** manda o modelo recusar com uma frase fixa se nenhum trecho tiver relação com a pergunta.

### 1.3 Mapa dos arquivos

| Arquivo | Função |
|---|---|
| `cli.py` | Interface única (REPL e subcomandos): `buscar`, `recomendar`, `perguntar`, `trechos`, `sinopse`, `usuario`, `usuarios`, `lam`, `ajuda`, `sair` |
| `src/sistema.py` | Carrega corpus, índices, ALS e RAG sob demanda; lê `config_p3.json` |
| `src/personalizacao.py`, `personalizacao_demo.py` | Reordenação de BM25 por ALS e demonstração comparativa |
| `src/als_store.py`, `persist_als.py` | Treina e persiste o ALS usado na demonstração |
| `src/dense_index.py`, `build_dense_index.py` | Índice denso (embeddings) com construção retomável |
| `src/rag.py` | Núcleo do RAG: prompt, fusão, portão, verificação de citações |
| `calibrar_recusa.py` | Calibra o limiar do portão de evidência |
| `src/rag_avaliacao.py`, `rag_avaliar.py` | Protocolo de avaliação do RAG (gera respostas e planilha de julgamento) |
| `avaliacao/criterios.md`, `avaliacao/perguntas.json` | Critérios e perguntas, **congelados em commit antes da primeira execução** |
| `config_p3.json` | Parâmetros (limiar do portão, λ, k, filtro de alfabeto) |
| `bench_hardware.py` | Medições de hardware que fundamentaram a escolha do modelo |
| `tests/` | Testes automatizados |

---

## 2. Como executar

Pré-requisitos: Python 3.10, ambiente virtual, [Ollama](https://ollama.com) instalado e aberto.

```
pip install -r requirements.txt
ollama pull hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M

python persist_als.py          # uma vez: treina e salva o ALS (~10 min)
python build_dense_index.py    # uma vez: índice denso de 100 mil livros (~67 min, retomável)
python calibrar_recusa.py      # opcional: reproduz a calibração do limiar
python cli.py                  # interface
python rag_avaliar.py          # avaliação do RAG
python -m pytest tests -q      # testes
```

Dados, índices e modelos pesados (`data/`, `als_p3.pkl`, `dense/`) não vão para o repositório; são gerados pelos scripts acima.

Exemplo de sessão (troque `ID_DO_USUARIO` por um id real, listado pelo comando `usuarios`):

```
usuario ID_DO_USUARIO
buscar heartbreak
recomendar 10
perguntar Existem livros sobre uma segunda chance no amor?
trechos
```

---

## 3. Decisões de projeto e justificativas

### 3.1 Tudo local, sem API externa
O roteiro proíbe enviar dados pessoais a uma API externa, e não há chave de API disponível. O modelo roda via Ollama, que escuta **somente em `127.0.0.1:11434`** (verificado com `netstat`). Os usuários da demonstração são identificadores anônimos do dataset.

### 3.2 Modelo de linguagem: Qwen2.5-3B (quantização Q4_K_M)
Hardware: Intel i5-8265U (4 núcleos), 7,9 GB de RAM, sem GPU CUDA.

| Modelo | Geração | Citou `[1]` no teste |
|---|---|---|
| Qwen2.5-1.5B | 16,2 tokens/s | não |
| **Qwen2.5-3B** | **10,7 tokens/s** | **sim** |

Escolhi o 3B porque a citação dos trechos é o requisito central do RAG, e o 1,5B não a fez no teste, apesar de ser mais rápido. O custo é o tempo: cerca de 11 a 37 s por pergunta (prompts de ~900 a 1.150 tokens). A primeira tentativa, com `llama-cpp-python`, falhou nesta máquina (instrução ilegal), por isso adotei o Ollama.

Parâmetros fixos para reprodutibilidade: temperatura 0, seed 0, contexto de 4.096 tokens.

### 3.3 Recuperação híbrida
- **BM25** sobre o corpus inteiro (295.311 livros): casa termos exatos e títulos.
- **Denso** (`intfloat/multilingual-e5-small`, 384 dimensões): casa significado quando a pergunta e a sinopse não compartilham palavras.
- **Fusão RRF (k=60)**: combina as duas listas por posição, sem precisar normalizar scores de escalas diferentes.

**Por que o índice denso tem 100 mil livros e não 295 mil:** a geração de embeddings rodou a ~17 a 20 documentos/s nesta máquina, ou seja, o corpus inteiro levaria algo como 4 a 5 horas, contra 66,5 minutos dos 100 mil. Selecionei os livros mais lidos (maior número de leitores), com descrição de pelo menos 100 caracteres e uma edição por obra. O BM25 cobre o corpus todo, então livros menos populares ainda podem ser encontrados pela via lexical. Textos truncados em 128 tokens; embeddings guardados em float16 (busca exata com numpy).

### 3.4 Reescrita da pergunta
O BM25 opera sobre sinopses em inglês, e as perguntas são em português. O próprio LLM converte a pergunta em uma consulta curta em inglês (3 a 8 palavras). O denso usa a pergunta original, pois o modelo é multilíngue.

### 3.5 Portão de evidência e limiar
Se a similaridade de cosseno do melhor trecho for menor que o limiar, o sistema recusa sem chamar o modelo. Calibrei com 29 perguntas (dentro e fora do escopo), que **não** entram na avaliação:

| | mínimo | mediana | máximo |
|---|---|---|---|
| Dentro do escopo | 0,819 | 0,841 | 0,874 |
| Fora do escopo | 0,783 | 0,808 | 0,844 |

As faixas se sobrepõem. Limiar adotado: 0,826, com uma pequena folga contra arredondamento. Consequências conhecidas: uma pergunta de dentro do escopo é barrada (0,819, "amor proibido"), e perguntas fora do escopo que soam como livros passam (por exemplo, sobre *Sapiens*, 0,844). O portão sozinho não resolve, por isso existe a segunda linha de defesa no prompt.

### 3.6 Personalização
Fusão de scores após normalização min-max: `final = (1-λ)·BM25 + λ·ALS`, com λ = 0,5 por padrão. Livros sem vetor ALS recebem a mediana do ALS no pool. O pool é formado pelos 100 melhores do BM25 (a partir de 300 brutos, com deduplicação por obra).

Varredura de λ (média das 5 consultas × 3 usuários):

| λ | Sobreposição busca × personalizada | Sobreposição entre usuários | Popularidade mediana | % poesia no top-10 |
|---|---|---|---|---|
| 0,00 | 1,00 | 1,00 | 31 | 22% |
| 0,25 | 0,87 | 0,84 | 33 | 25% |
| **0,50** | 0,69 | 0,65 | 41 | 33% |
| 0,75 | 0,45 | 0,43 | 99 | 37% |
| 1,00 | 0,07 | 0,29 | 191 | 40% |

Escolhi λ = 0,5 como ponto em que a lista muda de forma visível sem ser dominada pelo ALS: acima disso a popularidade mediana dispara (viés do ALS para livros populares). Além disso, λ = 0,5 oferece um compromisso razoável entre personalizar e preservar a intenção da consulta.

### 3.7 Iterações do prompt e do sistema (registro)
- **Prompt v1 → v2:** a v1 recusava mesmo com evidência (ex.: "segunda chance"). A v2 estreitou a regra de recusa, exigiu citar título junto do número e acrescentou dois exemplos (um com resposta, um com recusa). Em troca, passou a responder em alguns casos limítrofes (trade-off aceito).
- **Reescrita com exemplos:** testei exemplos de subgêneros no prompt de reescrita; eles vazaram para perguntas sem relação ("poemas clássicos" virou `classic poetry romance novels`). Revertido.
- **Aspas no REPL:** aspas digitadas entravam na pergunta e mudavam as similaridades; passaram a ser removidas.
- **Filtro de alfabeto latino:** para reduzir ruído de títulos em outros alfabetos. Sem efeito mensurável na calibração; mantido.

O prompt e o limiar foram **congelados em commit** antes da avaliação (`92b9f0e`).

---

## 4. Resultados dos projetos anteriores (não reavaliados)

| Projeto | Resultado |
|---|---|
| 1 — Busca | BM25 foi o melhor modelo: P = 0,59, R = 0,515, F1 = 0,510 (TF-IDF e Booleano abaixo) |
| 2 — Recomendação | ALS (256 fatores, α = 10): Recall@10 = 0,12018, NDCG = 0,06726, cobertura = 3,96%. Popularidade: 0,06312 / 0,03387 / 0,023% |

Esses números vêm dos relatórios dos Projetos 1 e 2. Aqui eles não foram recalculados: o foco deste projeto é a integração e o RAG.

---

## 5. Resultados da personalização

Consultas: *love, heartbreak, grief and loss, summer, wuthering heights*. Usuários de teste: três perfis distintos (poesia contemporânea; romance leve e paranormal; poesia infantil e clássica). Resultados completos em `ri_outputs/personalizacao.json`.

Os resultados indicam que a fusão com personalização (λ = 0,5) consegue incorporar as preferências individuais ao ranking, mas sua eficácia depende da consulta e da diversidade dos candidatos recuperados pelo BM25.

A personalização atua principalmente em consultas abertas e subjetivas, como heartbreak, nas quais diferentes perfis podem ter interesses distintos. O aumento da presença de poesia no top-10, de 10% na busca sem personalização para 50%, 60% e 20% conforme o perfil, indica que a fusão consegue direcionar os resultados de acordo com o histórico de preferências. Além disso, a diferenciação entre usuários com interesses em poesia e romance indica que o método consegue capturar diferenças relevantes entre perfis.

Entretanto, a personalização apresenta limitações. A alta sobreposição (0,9) entre os dois perfis de poesia sugere dificuldade em distinguir preferências mais específicas dentro de uma mesma categoria. Na consulta summer, a ausência de livros de poesia no pool do BM25 indica que a fusão não consegue recuperar conteúdos que não foram inicialmente selecionados pela busca. Já no controle wuthering heights, a introdução de livros sem relação com o título evidencia que a personalização pode prejudicar a relevância temática quando a consulta possui uma intenção específica, como a busca por uma obra determinada.

Assim, os resultados sugerem que a personalização funciona melhor como um mecanismo complementar de ordenação, especialmente em consultas amplas, mas não deve se sobrepor à intenção explícita da consulta. A fusão pode melhorar a experiência de usuários com preferências distintas, embora dependa da qualidade do conjunto inicial de candidatos e de mecanismos que preservem a relevância semântica da busca.

---

## 6. Avaliação do RAG

### 6.1 Protocolo
- 15 perguntas (9 com evidência no corpus, 6 sem), em `avaliacao/perguntas.json`.
- Critérios (**correta**, **fundamentada**, **sem invenção**) definidos em `avaliacao/criterios.md` e congelados em commit **antes** de rodar o sistema.
- Cada pergunta foi respondida pelo RAG e pelo **mesmo modelo sem recuperação** (um prompt de sistema neutro, sem trechos).
- Julgamento manual, binário (0/1), sem consultar totais; em caso de dúvida, 0. Planilha em `ri_outputs/rag_julgamento.csv`; o que o modelo recebeu em `ri_outputs/rag_trechos.md`.

### 6.2 Resultados


| Grupo | Métrica | RAG | Sem recuperação |
|---|---|---|---|
| sem evidência (n=6) | correta | 6/6 | 0/6 |
| | fundamentada | 6/6 | 0/6 |
| | sem invenção | 6/6 | 0/6 |
| com evidência (n=9) | correta | 7/9 | 0/9 |
| | fundamentada | 8/9 | 0/9 |
| | sem invenção | 8/9 | 0/9 |
| **total (n=15)** | correta | 13/15 | 0/15 |
| | fundamentada | 14/15 | 0/15 |
| | sem invenção | 14/15 | 0/15 |

Obs: O valor '0' do modelo sem recuperação para "fundamentada" é por construção, já que ele não recebe trechos.

Os resultados mostram que a recuperação de evidências trouxe um ganho expressivo em relação ao modelo sem recuperação, principalmente no controle de respostas sem suporte no corpus. O RAG acertou as seis perguntas sem evidência, indicando que o portão de evidência e as instruções de recusa foram eficazes em impedir respostas especulativas nesse grupo. Já nas perguntas com evidência, o sistema acertou sete das nove, demonstrando que conseguiu localizar e utilizar informações pertinentes na maior parte dos casos, embora ainda apresente falhas de recuperação ou de decisão.

A diferença entre os modelos também evidencia a importância de fornecer contexto documental ao modelo de linguagem. Sem recuperação, o modelo produziu respostas plausíveis, mas frequentemente recorreu a conhecimento externo, sugeriu títulos que não estavam no acervo ou não atendeu ao pedido. Isso reforça que, para uma aplicação de recomendação baseada em um catálogo específico, não basta gerar respostas coerentes: é necessário restringir as afirmações às informações efetivamente disponíveis.

Nas seis perguntas sem evidência no corpus, todas foram recusadas pelo sistema, mas por mecanismos distintos. Em quatro casos (P06, P09, P010 e P013), a consulta foi bloqueada pelo portão de evidência, pois a similaridade densa ficou abaixo do limiar estabelecido. Nas outras duas (P01 e P04), o portão permitiu a continuidade do processamento, mas o próprio modelo recusou responder após analisar os trechos recuperados. Desse modo, a taxa de recusa de 100% resultou da atuação combinada dos dois mecanismos, ou seja, o portão sozinho não é suficiente e necesssita de outra camada  de defesa (o prompt).

Além disso, os resultados devem ser interpretados como uma avaliação inicial, pois a amostra é pequena e o julgamento foi realizado por uma única pessoa. Portanto, os percentuais indicam o comportamento observado nesse conjunto de perguntas, mas não permitem afirmar que o desempenho se manterá em consultas mais amplas.

---

## 7. Três falhas reais

Para cada falha: pergunta/situação, o que aconteceu, causa provável e o que faria. Evidências em `ri_outputs/rag_respostas.json` e `rag_trechos.md`.

### Falha 1 — Recusa indevida em uma pergunta com evidência (P02)
- O que aconteceu: Na pergunta sobre livros de romance com inimigos ambientados em universidades, o RAG respondeu que não encontrou evidências no corpus. Entretanto, a pergunta estava classificada como contendo evidência. A recusa foi considerada incorreta, pois o sistema deixou de apresentar uma recomendação.
- Por que acho que aconteceu: O portão deixou a pergunta passar (similaridade 0,8365, acima do limiar de 0,826), e quem recusou foi o modelo. Os trechos recebidos, porém, não continham a combinação pedida: entre eles estava Never Be Tamed: A Standalone Enemy-to-Lovers Romance, cuja sinopse não menciona o ambiente universitário. Isso indica que a falha está na recuperação e não na decisão do modelo. A reescrita não traduziu a consulta (romance inimigo universidade ambientado), e o BM25 sobre sinopses em inglês trouxe ruído, como um livro de poesia em primeiro lugar; só a busca densa contribuiu com trechos de romance.
- O que faria: Analisaria os resultados individuais do BM25 e da busca densa para identificar em qual etapa ocorreu a perda de evidência. Também testaria consultas alternativas e uma estratégia de recuperação que considere separadamente os elementos da pergunta, reduzindo a possibilidade de uma consulta composta prejudicar a recuperação.

### Falha 2 — Recusa indevida em uma pergunta sobre verso livre (P012)
- O que aconteceu: Ao perguntar qual livro contém poemas de verso livre, o RAG novamente declarou que não encontrou evidências no corpus. Como a pergunta fazia parte do grupo com evidência, a recusa foi contabilizada como erro de correção.
- Por que acho que aconteceu:O portão deixou passar (0,8304) e o modelo recusou. A consulta do BM25 também ficou em português (poemas verso livre livro). Os cinco trechos eram de poesia, mas nenhum menciona verso livre, ou seja, a recusa foi coerente com o contexto indicando que a falha está na recuperação, ou na classificação da pergunta, que não foi verificada antes.
- O que faria: Testaria diferentes formas de traduzir e reescrever a consulta, incluindo termos específicos da área literária, como free verse. Também avaliaria se a recuperação densa consegue identificar esse conceito mesmo quando não há correspondência lexical direta.

### Falha 3 — Atribuição de característica não comprovada a um livro (P05)

- O que aconteceu: Na pergunta sobre romances no escritório, o RAG recomendou Occupational Hazard: The Ultimate Workplace Romance Box Set e Frisky and Fun Romance Box Collection: Contemporary Romance Anthology. O primeiro título é pertinente, pois sua sinopse menciona explicitamente romances no ambiente de trabalho. Entretanto, a sinopse do segundo apresenta apenas uma coletânea de romances contemporâneos, sem comprovar que suas histórias se passam em escritórios.Além disso, o trecho [1], Always, Boss: Bad Boy Office Romance Series Box Set, foi o melhor colocado tanto no BM25 quanto na busca densa, mas o modelo não o citou.
- Por que acho que aconteceu: O modelo pode ter generalizado a característica de um livro para outro por ambos pertencerem ao gênero romance. Isso indica uma falha na verificação individual das evidências: a presença de um livro pertinente não garante que todas as recomendações apresentadas atendam ao critério solicitado. A omissão do trecho [1] sugere que o modelo não prioriza os trechos mais bem ranqueados: ele escolheu [3] e [5] e deixou de fora a melhor evidência.
- O que faria: Reforçaria no prompt a exigência de validar cada recomendação individualmente, associando cada afirmação ao trecho correspondente e a explicar brevemente por que cada livro atende à consulta. Também testaria a verificação automática de citações, checando se o trecho citado contém termos da consulta, e consideraria sinalizar quando o trecho melhor ranqueado não é citado.

---

## 8. Limitações


- Cobertura do índice denso: contempla apenas 100 mil dos 295.311 livros disponíveis. Os demais dependem exclusivamente da recuperação BM25.
- Personalização limitada: demonstrada com apenas 3.000 usuários que possuem pelo menos 20 interações, e não com toda a base.
- Poucos perfis de teste: foram utilizados apenas três perfis e cinco consultas, sem métricas de relevância anotada.
- Custo computacional: geração das respostas leva de 11 a 37 segundos por pergunta em CPU, limitando a escalabilidade.
- Portão de evidência: as similaridades das perguntas dentro e fora do escopo apresentam faixas sobrepostas, podendo causar recusas indevidas ou permitir perguntas sem evidência.
- Avaliação reduzida: foram utilizadas apenas 15 perguntas e um único avaliador, o que limita a generalização dos resultados.
- Subjetividade do julgamento: apesar dos critérios binários previamente definidos, a avaliação manual pode envolver interpretações individuais.
- Dependência da recuperação inicial: a personalização não consegue recomendar livros que não estejam presentes no conjunto de candidatos recuperados pelo BM25.

---

## 9. Demonstração (roteiro de defesa)

1. `usuario ID_DO_USUARIO` → `buscar love` → comparar com `usuario nenhum` → `buscar love`.
2. `recomendar 10` para dois usuários diferentes.
3. `perguntar` com uma pergunta com evidência (mostrar `trechos`).
4. `perguntar` com uma pergunta sem evidência (mostrar a recusa e se veio do portão ou do modelo).
5. Mostrar uma das falhas da seção 7.

(Ollama precisa estar aberto.)

---

## 10. Uso de IA

Ferramentas de IA foram utilizadas para a estrutura inicial deste README (seções, diagramas Mermaid e tabelas de números) a partir dos resultados do projeto. Também foram utilizadas como apoio para a construção do código e para a integração entre os sistemas isolados. Todos os resultados e saídas foram validados. Por fim, a IA forneceu apoio para o refinamento dos textos do README e para verificar se os critérios de avaliação faziam sentido, ou seja, se havia alguma falha de lógica que eu não tivesse percebido ao longo do desenvolvimento, e forneceu sugestões para regras de casos que eu não havia considerado. No entanto, todas as sugestões foram avaliadas e revisadas por mim.