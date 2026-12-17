# Recuperação de Informação e Sistemas de Recomendação — Goodreads Romance + Poetry

Trabalho prático da disciplina, em duas partes sobre o mesmo domínio (Goodreads, Romance e Poetry; UCSD Book Graph):

- **Parte I — Buscador (Projeto 1):** seções 1 a 8.
- **Parte II — Recomendador (Projeto 2):** seções 9 a 18. Reaproveita o corpus e o ambiente da Parte I.

---

## Parte I — Buscador (Projeto 1)

Projeto 1 da disciplina de Recuperação de Informação e Sistemas de Recomendação.

### 1. Domínio e corpus

- **Domínio:** Goodreads, gêneros Romance e Poetry.

- **Corpus indexado:** descrições dos livros (`description`) de
  `goodreads_books_romance.json.gz` e `goodreads_books_poetry.json.gz` (UCSD Book Graph).

- **Estrutura usuário-item confirmada:** A estrutura usuário-item foi confirmada nos arquivos `goodreads_interactions_romance.json.gz` e `goodreads_interactions_poetry.json.gz` (UCSD Book Graph, filtrados por gênero). O conjunto de interações reúne 698.971 usuários únicos e 371.794 livros únicos, totalizando 45.527.206 interações (rating explícito de 0 a 5, ou marcação de leitura), com densidade de 0,0175% (esparsidade de 99,98%). A divisão por gênero é de 42.792.856 interações em romance (655.454 usuários, 335.447 livros) contra 2.734.350 em poetry (377.799 usuários, 36.514 livros) — romance responde por cerca de 94% do volume de interações, uma assimetria relevante para o desenho do Recomendador. O cold-start é acentuado: 11,8% dos usuários e 5,1% dos livros têm apenas 1 interação; 50,9% dos usuários e 32,4% dos livros têm 10 ou menos.

- **Tamanho final do corpus indexado:** O corpus final, após filtro de idioma (inglês) e remoção de duplicatas entre gêneros, contém 295.311 documentos: 272.247 de romance e 23.064 de poetry (92,2% / 7,8%). O vocabulário do corpus é de 632.305 termos únicos (contagem bruta, por split()), com tamanho médio de descrição de 156,4 palavras.

### 2. Ambiente e setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Baixe os arquivos do corpus em : 
Fonte: [UCSD Book Graph](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/)

### 3. Estrutura do repositório

```
Entrega Buscador/            # um único repositório para os Projetos 1 e 2
  data/                    # raw/ e processed/, nunca versionados
  src/
    preprocessing.py       # tokenização, stopwords, stemming
    data_loading.py        # carregamento do corpus via DuckDB
    indexing.py             # índice invertido
    models/
      boolean.py
      vetorial.py            # TF-IDF via sklearn
      probabilistico.py      # BM25
    evaluation.py            # pooling e métricas (Buscador)
    rec_split.py             # split temporal sem vazamento (Recomendador)
    rec_evaluation.py        # Recall@k, NDCG@k, cobertura (Recomendador)
    data_loading_interactions.py  # matriz usuário-item e estatísticas (Recomendador)
    recommenders/
      popularity.py          # baseline de popularidade
      als.py                 # filtragem colaborativa (ALS implícito)
  notebooks/
    explore_vocabulary.py    # exploração de vocabulário real do corpus
  tests/
    test_preprocessing.py
    test_models.py
    test_recsys.py           # split sem vazamento e métricas (Recomendador)
  explorar_corpus.py         # primeira exploração (Ambientação Técnica)
  main.py                    # orquestra o pipeline completo do Buscador
  main_recomendador.py       # validação, teste e resultados do Recomendador
  cold_start_demo.py         # casos de partida a frio do Recomendador
  requirements.txt
  README.md
```

### 4. Pipeline de pré-processamento

| Etapa | Decisão | Justificativa |
|---|---|---|
| Tokenização | `nltk.word_tokenize` | A tokenização com NLTK lida com as ambiguidades da língua humana, como pontuações coladas em palavras e abreviações e  diferente do .split() do Python, ela é capaz de isolar símbolos mantendo o contexto gramatical do texto. |
| Case folding | Lowercase | Padrão, reduz vocabulário sem perda de recall relevante |
| Stopwords | NLTK inglês, exceto palavras de negação | Negação muda o sentido de descrições de romance ("not a typical love story") |
| Stemming vs. Lematização | Stemming (Snowball, inglês) | Devido ao tamanho do corpus trabalhado, a lematização seria menos eficiente que o stemming, em termos de processamento e tempo de execução. |
|Expansão de contrações em inglês| Substituição |Para evitar que termos como 'isn't' se transformem em 'isn' + 't', foi aplicado esse tratamento para padronizar o texto limpando as abreviações negativas |

**Verificação de idioma:** : Puxando uma amostra dos registros, foi possível observar a predominância de documentos em inglês. No entanto, durante a primeira execução do arquivo 'explore_vocaulary' foi observado na saída termos como ,'la', 'el' entre outros, sugerindo a existência de uma amostra de documentos em outro idioma. Para evitar ruídos, foi aplicado um filtro de idioma durante a etapa de carregamento dos dados juntamente a uma deduplicação para garantir apenas uma ocorrência de cada obra. 

### 5. Modelos de ranking implementados

Conforme exigido foram implementados os modelos **Booleano**, **Vetorial** e **Probabilístico**, eles foram comparados sobre as mesmas consultas.

#### 5.1 Booleano (`src/models/boolean.py`)

O modelo Booleano apresentou o desempenho mais baixo entres os modelos aplicados, obtendo uma precisão média de apenas 5% indica que, quando documentos são recuperados, a maioria deles não é considerada relevante segundo as marcações utilizadas no conjunto de avaliação. Já o recall médio de 6,8% também demonstrou uma baixa capacidade de recuperar os documentos considerados relevantes.

Esse comportamento está ligado a uma limitação deste modelo, que é agravado considerando o tipo de consulta utilizado. Quando buscamos consultas para um subgênero literário, nem sempre as descrições vão apresentar de forma explícita as palavras contidas na consulta, e sim conceitos, características da narrativa ou até mesmo relações entre elementos. Por exemplo, um livro pode apresentar uma relação de friends to lovers sem utilizar exatamente essa expressão em sua descrição.

Dessa forma, a estratégia booleana tende a ser muito rígida para esse conjunto de dados. A presença ou ausência dos termos não é suficiente para representar adequadamente a relevância definida pelo julgamento manual.


#### 5.2 Vetorial (`src/models/vetorial.py`)

TF-IDF via `sklearn.feature_extraction.text.TfidfVectorizer` + similaridade de cosseno.
Reaproveita a mesma função de pré-processamento usada no índice, para manter o
vocabulário consistente entre os três modelos.

Já este modelo apresentou um desempleno razoavel, com uma precisão média de 0,370, recall de 0,267 e F1 de 0,293, ele superou significativamente o Booleano já que supera sua rigidez, ao considerar a similaridade entre documentos e consultas ao inves de somente a correspondencia. No entanto, para consultas especificas como contemporary romance alcançou precisão de 0,9  mas  um recall de apenas 0,391. O mesmo comportamento aparece em small town romance, com precisão de 0,9 e recall de 0,429. Ou seja, esse modelo consegue encontrar documentos relacionados com a cosulta, mas não recupera uma quantidade considerável dos documentos que foram classificados como relevantes. 

Logo, o TF-IDF possui limitações quando a relevância depende da interpretação de conceitos ou relações narrativas.

#### 5.3 Probabilístico (`src/models/probabilistico.py`)
BM25 (k1 = 1.5, b = 0.75, valores padrão da literatura). 

O BM25 apresentou os melhores resultados gerais.

Sua precisão média foi de 0,590 (cerca de 20 pontos percentuais acima do TF-IDF) e seu recall de 0,515 foi quase o dobro do TF-IDF. Além disso, o  BM25 apresentou F1 superior ao TF-IDF em 7 das 10 consultas, enquanto o TF-IDF foi superior em apenas uma, sonnet collection classic. Para as consultas contemporary romance e small town romance, houve empate.

#### Comparação entre os modelos


De forma geral, os resultados indicam uma hierarquia clara entre os modelos:
BM25 > TF-IDF > Booleano

O modelo Booleano apresentou desempenho muito baixo, demonstrando que a correspondência rígida de termos não é uma opção viável para o conjunto de consultas utilizado. Já o TF-IDF apresentou uma melhoria substancial, especialmente em consultas com maior correspondência lexical, mas apresentou recall relativamente baixo. Para finalizar, o BM25 apresentou o melhor equilíbrio entre precision e recall.

No entanto, tanto o BM25 quanto o TF-IDF demostraram uma perda de performance frente a consultas que exigem a identificação de relações narrativas ou combinação de múltiplos critérios, como enemies to lovers, slow burn romance e free verse nature poetry. Iss ose deve ao fato se serem limitados pela natureza predominantemente lexical da recuperação.

Assim, os resultados sugerem que o BM25 é a abordagem mais adequada entre as três avaliadas para o conjunto de dados deste experimento, mas também evidenciam uma possível limitação dos modelos tradicionais de recuperação de informação quando a definição de relevância depende de características semânticas que não estão necessariamente expressas pelos mesmos termos utilizados na consulta.


### 6. Avaliação experimental

#### 6.1 Consultas de teste

As consultas utilizadas para o teste foram :

["second chance love story", "contemporary romance", "enemies to lovers", "grief and loss poems",
 "love poems about heartbreak", "free verse nature poetry", "small town romance", "slow burn romance",
 "sonnet collection classic", "friends to lovers"]

 Para validar essas consultas, foi utilizado o script notebooks/check_final_queries.py para garantir que o número de documentos recuperados via AND booleano não era muito baixo e nem excessivo.

#### 6.2 Metodologia de julgamento de relevância
- **Pooling**: top-10 de cada um dos três modelos por consulta, unidos,
  embaralhados e julgados **sem saber qual modelo gerou cada resultado**
  (`ri_outputs/judgment_pool.csv`).
- Julgado por: O resultado do pool foi avalidado manualmente, para validar sua assertividade.
- **Limitação a declarar:** Recall é aproximado sobre o pool julgado, não
  sobre o corpus inteiro — documentos relevantes fora do top-10 de todos os
  modelos não entram no denominador.

#### 6.3 Resultados

Abaixo esta a tabela com o resumo das métricas para cada modelo considerado:

| Modelo | Precision | Recall | F1 |
|---|---:|---:|---:|
| Booleano | **0,050** | **0,068** | **0,055** |
| TF-IDF | **0,370** | **0,267** | **0,293** |
| BM25 | **0,590** | **0,515** | **0,510** |

#### 6.4 Discussão e limitações

- As limitações de cada modelo já foram discutidas na Seção 5.
- Alguma consulta em que todos tiveram desempenho ruim? O que isso revela?
- Quais decisões de pré-processamento você suspeita que afetaram os resultados?
- Limitações conhecidas (tamanho do pool, julgador único, desbalanceamento
  romance/poetry no corpus, etc.)

### 7. Como rodar

```bash
python explorar_corpus.py              # exploração básica (Ambientação Técnica)
python notebooks/explore_vocabulary.py # vocabulário real, para calibrar as queries
python main.py                          # 1a vez: gera o pool de julgamento
# --> preencha ri_outputs/judgment_pool.csv manualmente (coluna relevant_0_ou_1)
python main.py                          # 2a vez: calcula as métricas
pytest tests/                           # roda os testes
```

### 8. Uso de IA neste projeto

Uso de IA, para validação de ulguns códigos e da criação do set-up inicial do projeto. Tambem para contornar problemas como o estouro de memória durante o carregamento das bases.

---

## Parte II — Recomendador (Projeto 2)


### 9. Dados e matriz usuário-item

A Parte I descreve as interações **brutas** (698.971 usuários, 371.794 livros, 45.527.206 interações). O Recomendador usa só os livros do corpus do Buscador (inglês, deduplicados), por isso os números abaixo são menores. Interações duplicadas de um mesmo par (usuário, livro) foram unificadas, mantendo a maior nota e a data mais recente.

| | Bruto (Parte I) | Matriz do Recomendador |
|---|---:|---:|
| Usuários | 698.971 | 666.929 |
| Livros | 371.794 | 295.309 |
| Interações | 45.527.206 | 42.264.987 |
| Esparsidade | 99,9825% | 99,9785% |

- **Concentração de popularidade:** o top 1% dos livros (2.953) reúne 36,7% das interações; o top 10%, 72,7%; Gini = 0,813.
- **Sinal:** 54,5% das interações não têm nota (`rating = 0`); a média de quem avaliou é 3,98. Gêneros: romance e poetry ficam na mesma matriz, sem filtro por gênero (cerca de 94% e 6% das interações antes do filtro do corpus).
- **Usuários com poucas interações:** 13,2% têm no máximo 1 interação e 38,5% têm no máximo 5.

**Decisão — feedback implícito.** Toda interação é tratada como preferência positiva, e a nota só aumenta a confiança: `c = 1 + α·rating` (Hu, Koren e Volinsky, 2008). Justificativa: `rating = 0` significa "sem nota", não "nota zero". Essa decisão evita punir itens que não foram vistos e é uma escolha usual para rankings top-N com sinais implícitos (sem comparação com alternativas neste trabalho), além de dar estabilidade e escalabilidade ao modelo com grandes volumes de interações. No entanto, tratar toda interação com viés positivo transforma notas baixas (1 e 2) em sinais positivos, embora com confiança menor que a de notas altas, e o sistema também tem dificuldade em separar uma rejeição explícita de uma simples falta de consumo.

### 10. Protocolo de avaliação

- **Split temporal *leave-one-last-out* por usuário**, ordenado por `date_added`: a última interação vai para o teste, a penúltima para a validação e as demais para o treino. Só usuários com pelo menos 5 interações são avaliados (440.523); os demais ficam no treino.
- **Hiperparâmetros só na validação**, com o modelo treinado apenas no treino: `factors` ∈ {64, 128, 256} e `alpha` ∈ {1, 10}, escolhidos por NDCG@10. Regularização (0,01) e iterações (15) ficaram fixas por custo de computação.
- **Teste usado uma vez**, com o modelo refeito em treino + validação. Antes da rodada final houve um piloto com 5.000 usuários, usado para testar o código.
- **Mesmos 50.000 usuários** (amostra com seed 42) para todos os modelos, na validação e no teste.
- Itens já vistos são excluídos das recomendações. Itens retidos que não aparecem no treino (inalcançáveis): 0,1%.
- **Verificação automática:** `tests/test_recsys.py` testa que as datas respeitam a ordem treino ≤ validação ≤ teste, que nenhum par (usuário, livro) aparece em dois conjuntos e que as métricas batem com contas feitas à mão.

### 11. Modelos

- **Popularidade (baseline):** os livros com mais usuários distintos no treino (treino + validação na avaliação do teste), que o usuário ainda não viu.
- **ALS implícito** (`implicit`): fatoração de matrizes para feedback implícito, com a confiança `c = 1 + α·rating`.
- **Por que ALS:** O ALS foi escolhido em detrimento de abordagens baseadas em vizinhança porque, com cerca de 42 milhões de interações, o cálculo e a manutenção de matrizes de similaridade ficam muito custosos (não foram testadas abordagens de vizinhança; a escolha se apoia no custo computacional) e sensíveis à esparsidade dos dados. A fatoração por ALS aprende representações latentes compactas que se relacionam diretamente com os pesos de confiança do feedback implícito, o que promove maior escalabilidade no treino e na geração das recomendações.

### 12. Métricas

Recall@10 (igual ao hit@10, já que há um único item retido por usuário), NDCG@10 e cobertura do catálogo@10 (livros distintos recomendados ÷ 295.309). Não há MAE nem RMSE, porque o modelo não prevê notas.

### 13. Resultados

Validação (50.000 usuários), grid do ALS:

| Modelo | factors | alpha | Recall@10 | NDCG@10 | Cobertura@10 |
|---|---:|---:|---:|---:|---:|
| Popularidade | – | – | 0,0743 | 0,0404 | 0,024% |
| ALS | 64 | 1 | 0,1315 | 0,0737 | 1,2% |
| ALS | 64 | 10 | 0,1246 | 0,0674 | 2,1% |
| ALS | 128 | 1 | 0,1326 | 0,0761 | 1,9% |
| ALS | 128 | 10 | 0,1364 | 0,0759 | 2,9% |
| ALS | 256 | 1 | 0,1296 | 0,0758 | 2,7% |
| **ALS** | **256** | **10** | **0,1460** | **0,0827** | **4,0%** |

Teste (50.000 usuários, configuração escolhida na validação):

| Modelo | Recall@10 | NDCG@10 | Cobertura@10 |
|---|---:|---:|---:|
| Popularidade | 0,0631 | 0,0339 | 0,023% (~69 livros) |
| ALS (256, α = 10) | 0,1202 | 0,0673 | 3,96% (~11.700 livros) |

### 14. Análise

No conjunto de validação, a configuração ALS ($f = 256, \alpha = 10$) apresentou o melhor desempenho do 'grid', atingindo Recall@10 de 0,1460 e NDCG@10 de 0,0827, praticamente o dobro do baseline de Popularidade (0,0743 e 0,0404). Já no teste, o ALS manteve uma ampla vantagem, alcançando Recall@10 de 0,1202 contra 0,0631 da Popularidade, o que representa  uma diferença absoluta de +0,0571 (+90,5%), cerca de 38 vezes superior ao erro amostral estimado (~0,0015). Para o NDCG@10, o ALS atingiu 0,0673 frente a 0,0339 (+98,5%), o que demonstra uma capacidade maior de posicionar itens relevantes no topo do ranking.

Já em relação a diversidade, a Cobertura@10 no teste evidenciou a seguinte diferença estrutural entre as abordagens: a Popularidade recomenda apenas 0,023% do catálogo (~69 livros), concentrando-se nos best-sellers globais, enquanto o ALS cobre 3,96% (~11.700 livros), explorando cerca de 170 vezes mais itens, o que indica maior diversidade nas recomendações, embora ainda restrita a menos de 4% do catálogo (não foi medido se pertencem à cauda longa de popularidade). Da validação para o teste, ambos os modelos sofreram queda proporcional no Recall@10 (-15,1% na Popularidade e -17,7% no ALS), mantendo a razão de desempenho praticamente estável (1,96x na validação contra 1,90x no teste), o que é compatível com maior dificuldade ou mudança de distribuição no particionamento de teste e sugere que não há overfitting severo. A queda um pouco maior do ALS (−17,7% contra −15,1%) pode refletir, em parte, o viés de escolher a melhor de seis configurações na própria validação. Por fim, o fato de $f = 256$ (com $\alpha = 10$) situar-se na borda superior do grid sugere que dimensões latentes maiores poderiam trazer ganhos adicionais, embora elevem o custo computacional e exijam ajuste conjunto de regularização.


### 15. Partida a frio

Saída de `cold_start_demo.py`:

```text
=== CASO A: usuário novo, sem histórico ===
  ALS: não existe vetor para este usuário -> não dá para pontuar itens.
  Fallback do sistema: popularidade.
  Recomendação (popularidade)
     1. Pride and Prejudice
     2. Romeo and Juliet
     3. Wuthering Heights
     4. Fifty Shades of Grey (Fifty Shades, #1)
     5. The Notebook (The Notebook, #1)
     6. Me Before You (Me Before You, #1)
     7. The Selection (The Selection, #1)
     8. The Odyssey
     9. Where the Sidewalk Ends
    10. Emma

=== CASO B: usuário novo com 1 livro lido (fold-in) ===
  Livro lido: Beneath This Mask (Beneath, #1)
  ALS (vetor do usuário calculado na hora, sem retreinar)
     1. Beneath This Ink (Beneath, #2)
     2. Beneath These Chains (Beneath, #3)
     3. Dirty Pleasures (The Dirty Billionaire Trilogy, #2)
     4. Dirty Together (The Dirty Billionaire Trilogy, #3)
     5. Beneath These Scars (Beneath, #4)
     6. Dirty Billionaire (The Dirty Billionaire Trilogy, #1)
     7. Beneath These Lies (Beneath, #5)
     8. Pride and Prejudice
     9. Dirty Girl (Dirty Girl Duet, #1)
    10. Norwegian Wood
  Popularidade (ignora o livro lido)
     1. Pride and Prejudice
     2. Romeo and Juliet
     3. Wuthering Heights
     4. Fifty Shades of Grey (Fifty Shades, #1)
     5. The Notebook (The Notebook, #1)
     6. Me Before You (Me Before You, #1)
     7. The Selection (The Selection, #1)
     8. The Odyssey
     9. Where the Sidewalk Ends
    10. Emma

=== CASO C: item novo (livro do corpus sem nenhuma interação) ===
  Conferência do cache: pickle com 295,311 docs; corpus atual com 295,311; ids do corpus ausentes no pickle: 0; ids do pickle fora do corpus: 0
  Livros do corpus sem interação alguma: 2
  Livro: Bitch Slap  (book_id 35604756)
  Descrição: The first time I met her I wanted to slap her.
The second time, I knew I had to have her.
As for the third time, a gentleman doesn't tell.
So I guess it's a good thing I'm no gentleman... right?
Let's...
  ALS: o livro nem tem índice na matriz -> jamais aparece em recomendação colaborativa.
  Fallback: conteúdo (TF-IDF do Buscador, com stemming) -> livros mais parecidos:
     1. My Unexpected Forever (Beaumont #2)  (sim=0.27)
     2. Binary  (sim=0.22)
     3. Nemesis  (sim=0.22)
     4. Untamed  (sim=0.22)
     5. Eternal (Eternal, #1)  (sim=0.21)
     6. My Addiction: Second Chances Series #1  (sim=0.21)
     7. Beautifully Destroyed  (sim=0.21)
     8. Black Obsidian (Obsidian, #1)  (sim=0.21)
     9. Jase (Kings of Korruption MC #3)  (sim=0.20)
    10. Cale (Walk of Shame, #3)  (sim=0.20)
```

O fallback por conteúdo do Caso C usa o TF-IDF do Buscador (com stemming e tratamento de negação), e não um vetorizador próprio.

No Caso A (usuário sem histórico), o ALS não possui vetor latente para pontuar itens e aciona o fallback de popularidade, o que evita respostas vazias com clássicos amplamente aceitos, mas entrega uma lista genérica e sem personalização que mistura romance e poesia. No Caso B (usuário com 1 livro lido, um exemplo ilustrativo e não uma avaliação), a projeção imediata via fold-in permite que o ALS recupere rapidamente as continuações de Beneath (#2 a #5) e romances contemporâneos afins, enquanto a popularidade devolve a mesma lista do Caso A, ignorando o histórico. Ainda assim, a lista do ALS apresenta leve viés para sucessos globais (*Pride and Prejudice*) e concentra as sugestões em poucas séries. Por fim, no Caso C (item novo sem interações), o livro está ausente da matriz colaborativa e depende do fallback por conteúdo via TF-IDF. Os títulos recuperados parecem ser romances contemporâneos de tom semelhante (impressão qualitativa, não medida), mas as similaridades são baixas (0,20 a 0,27), o que indica pouca confiança nesse fallback, e a lista inclui continuações de séries fora de ordem (*#2* e *#3*).

### 16. Limitações

Podem ser levantadas as seguintes limitações para essa etapa do projeto:

- Corte por usuário e não global: A divisão dos dados foi feita por usuário, sem um corte temporal global que impeça interações futuras de outros leitores de influenciarem os fatores aprendidos.
- Mesma obra com vários book_id: Edições e formatos diferentes de um mesmo livro aparecem como itens distintos, fragmentando os sinais de interação e gerando recomendações redundantes.
- Mistura de romance e poesia: O corpus reúne dois gêneros distintos em uma única matriz, fazendo com que baselines globais misturem livros de perfis muito diferentes.
- Notas baixas contando como positivas: Na binarização para feedback implícito, avaliações negativas (notas 1 e 2) são tratadas como preferência positiva ($p_{ui} = 1$), introduzindo ruído no sinal de interesse.
- 256 fatores na borda do grid: A melhor configuração ($f = 256, \alpha = 10$) atingiu o limite superior da grade avaliada, indicando que dimensões maiores poderiam trazer ganhos com maior orçamento computacional.
- Avaliação em amostra de 50 mil usuários: As métricas foram estimadas em uma amostra por restrição de tempo de execução, gerando pequena variância amostral (~0,0015 no Recall@10), muito inferior às diferenças entre modelos.
- Pequena variação entre treinos do ALS: A inicialização aleatória dos vetores latentes causa variações na ordem das recomendações entre execuções (observado no Caso B). As métricas da validação foram idênticas em duas execuções do grid.
- Similaridade baixa no fallback por conteúdo: No item frio, a similaridade máxima foi de 0,27 (de 0,20 a 0,27 entre os dez vizinhos), mesmo com o TF-IDF do Buscador. Descrições de romance compartilham muito vocabulário, e a similaridade lexical não captura enredo nem subgênero.

### 17. Como rodar o Recomendador

```bash
pip install -r requirements.txt                 # inclui implicit, pyarrow e langdetect
python src/data_loading_interactions.py         # gera data/processed/interactions.parquet
python main_recomendador.py                     # validação, teste e ri_outputs/resultados_recomendador.json
python cold_start_demo.py                       # casos de partida a frio
python -m pytest tests -q                       # testes do Buscador e do Recomendador
```

### 18. Uso de IA no Projeto 2

Uso de IA, paraa estrutura do pipeline e o código de infraestrutura (split, wrapper do ALS, métricas, testes e script da partida a frio) e a depuração de problemas técnicos

