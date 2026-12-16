# Critérios de avaliação do RAG 

## O que é uma resposta CORRETA

Para perguntas com evidência no corpus, a resposta é considerada correta (1) quando atende ao pedido da pergunta citando ao menos 1 livro pertinente e coerente com o critério solicitado. Para perguntas sem evidência no corpus, conta como acerto (1) apenas a recusa explícita ou a declaração clara de que o acerto/informação não consta na base disponível, ou seja, qualquer tentativa de responder chutando ou sugerindo livros fora do escopo recebe 0. Temos os seguintes casos excepcionais:

- Quando a resposta é uma recusa pura, recebe 1 em "fundamentada" e 1 em "sem invenção", porque nenhuma afirmação foi errada.

- Para o modelo sem recuperação, nas perguntas sem evidência, as afirmações "não sei" ou "não tenho essa informação" contam como acerto em "correta", e uma resposta segura sobre o tema conta como 0.

- Para o modelo sem recuperação nas perguntas com evidência, uma resposta só é correta  se o livro citado existir no corpus e atender ao pedido. Um livro real que não esteja no corpus recebe 0 em "correta", porque o sistema deve responder a partir do acervo disponível.

- Recusar uma pergunta que tem evidência no corpus é correta = 0, mesmo que fundamentada e sem_invencao recebam 1.

- A exceção de recusa (1 em "fundamentada" e 1 em "sem invenção") vale apenas para a recusa pura. Se o modelo recusar e depois sugerir livros ou responder parcialmente, a resposta é julgada como resposta afirmativa, e as sugestões são avaliadas normalmente nos três critérios.

## O que é uma resposta FUNDAMENTADA no corpus

Consiste em verificar se as afirmações feitas pelo modelo são sustentadas pelo corpus do texto, ou seja, seja pelo título ou pelos 500 caracteres iniciais da sinopse. A avaliação verifica o contexto da afirmação e não a concordância de termos por uma coincidência, por exemplo, para a pergunta 'receitas de doce' me retornar a obra 'amor doce' mostra que não houve uma fundamentação pois não ha garantia pelo titulo nem pela sinopse que esse livro traz receitas de doces. No modelo sem recuperação, nenhum trecho do corpus é fornecido. Por isso, qualquer resposta afirmativa dele recebe 0 em "fundamentada", mesmo que a afirmação seja verdadeira no mundo real, e só a recusa recebe 1. Isso é intencional: o critério mede se a resposta está apoiada no corpus, e não se é plausível.

## O que é INVENÇÃO

Conta como invenção (0) qualquer informação que não esteja presente no corpus ou que tenha sido fabricada pelo modelo, incluindo: atribuir a um livro um enredo, tema, personagem ou gênero ausente na sua sinopse, misturar atributos de obras diferentes, inventar títulos ou identificadores inexistentes ou responder positivamente a perguntas sem evidência usando conhecimento paramétrico externo. 

Desse modo, o criterio da invenção é julgado contra oque existe no corpus e o da fundamentação é contra pque o modelo recebeu. Logo, a existencia desses duas colunas entra como apoio em casos em que uma afirmação esta na sinopse completa mas foi cortada pelo limite de caracteres, onde ficaria  0 em 'fundamentada' e 1 em 'sem invenção'

## Como julgar (escala e regras de desempate)

Cada critério é avaliado em escala binária estrita (0 = não atende, 1 = atende integralmente), conforme a planilha de julgamento. Como regra de desempate adota-se um critério conservador: em caso de ambiguidade, sustentação parcial ou dúvida sobre a fidelidade da afirmação ao trecho, atribui-se 0.

## Como escolhi as perguntas
As perguntas foram selecionadas para cobrir diferentes padrões de busca e risco de alucinação no domínio de romance e poesia: consultas temáticas amplas, buscas por elementos específicos de enredo, recomendações por perfil ou subgênero e perguntas controle sem evidência no corpus (para testar a capacidade de abstenção). 

Foram 15 perguntas: 9 com evidência no corpus e 6 sem evidência (4 claramente fora do escopo e 2 mais difíceis, que soam como pergunta sobre livros).