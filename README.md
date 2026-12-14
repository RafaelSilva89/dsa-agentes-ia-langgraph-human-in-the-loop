# Agentes de IA com LangGraph — ferramentas, memória, estado, workflow e Human-in-the-Loop

🕸️ **Estudo de Caso 2** do curso **Construção e Deploy de Agentes de IA**, da Data Science Academy: um sistema em que **dois agentes de IA** pesquisam na internet, respondem a uma pergunta e **só continuam se uma pessoa autorizar**. Em resumo:

- **O cérebro** — o LLM open-source `llama3.2`, que roda no próprio computador com o **Ollama**, sem chave de API nem custo por uso
- **O fluxo** — o **LangGraph** organiza quem trabalha, em que ordem e com quais informações
- **A supervisão** — o **Human-in-the-Loop** pausa o sistema e espera a decisão de uma pessoa

> ### ⭐ O resultado
> Pergunta: *"Quem foi eleito Presidente dos EUA em 2024?"*
>
> | Quem responde | Resposta |
> |---|---|
> | **LLM sozinho** | *"Não posso fornecer informações sobre eleições futuras [...] Minha última atualização foi em dezembro de 2023."* |
> | **Sistema com agentes** | *"Donald Trump foi eleito Presidente dos EUA em 2024, derrotando Kamala Harris [...]"* |
>
> O modelo é o mesmo. O que mudou foi o acesso a ferramentas e a um fluxo de decisão. → [Etapa 8](#etapa-8--multi-agente-e-human-in-the-loop)

Todo o código está em um único notebook, [`EstudoCaso2.ipynb`](EstudoCaso2.ipynb). Este README explica **o que cada parte faz e o que ela acrescenta à anterior**, para um leigo acompanhar o aprofundamento do projeto.

**Navegação:** [Visão geral](#visão-geral) · [Agentes e ferramentas](#os-agentes-e-suas-ferramentas) · [Evolução do código](#a-evolução-do-código-em-oito-etapas) · [Human-in-the-Loop](#human-in-the-loop-humano-no-circuito) · [Como rodar](#como-rodar) · [Limitações](#limitações) · [Glossário](#glossário)

---

## Visão geral

![Arquitetura do sistema: usuário e Ollama no computador, grafo LangGraph com dois agentes e decisão humana, e fontes na internet](arquitetura-linkedin.svg)

**O caminho da informação** (os números seguem os círculos do desenho):

1. **A pergunta entra.** Ela é guardada no **Estado**, a memória do fluxo, e chega ao `AgenteDSA1`.
2. **O agente pensa.** Ele consulta o `llama3.2`, que devolve um JSON com a ferramenta a usar e os dados para ela.
3. **O agente pesquisa.** O fluxo segue para `dsa_tool_busca`, que consulta o DuckDuckGo e devolve o resultado ao agente.
4. **O agente responde.** Com a informação em mãos, ele aciona `dsa_tool_resposta_final`, que grava a resposta no Estado.
5. **A pessoa decide.** O sistema para e pergunta: *"Devo continuar? [s/n]"*.
6. **`s` = continuar.** O `AgenteDSA2` consulta a Wikipedia e responde de novo. A pessoa decide outra vez.
7. **`n` = parar.** O fluxo termina e o notebook mostra a última resposta guardada.

> A imagem também está em [`arquitetura-linkedin.png`](arquitetura-linkedin.png), em alta resolução.

---

## Os agentes e suas ferramentas

Um **agente de IA** é um programa que usa um LLM para **decidir o que fazer** e pode chamar **ferramentas** para agir. *Analogia:* o LLM é alguém inteligente trancado em uma sala sem internet. As ferramentas são os ajudantes que saem, buscam a informação e a trazem de volta.

### O que faz cada agente

| | **AgenteDSA1** | **AgenteDSA2** |
|---|---|---|
| **Papel** | Especialista em notícias: encontra a resposta | Enriquece a resposta com uma segunda fonte |
| **Quando entra** | No início do fluxo | Só depois que a pessoa responde `s` |
| **O que recebe** | A pergunta do usuário (`user_q`) | A resposta já entregue (`output`) |
| **Ferramentas** | `dsa_tool_busca` e `dsa_tool_resposta_final` | `dsa_tool_wikipedia` e `dsa_tool_resposta_final` |
| **Instruções** | `prompt` | `prompt_2`, que pede **uma única** consulta à Wikipedia |
| **Função no código** | `dsa_agente_node` | `dsa_agente_node_2` |

Os dois usam o mesmo LLM e a mesma função de execução. O que os diferencia são **as instruções, as ferramentas e a informação recebida**.

### O que faz cada ferramenta

| Ferramenta | Ligada a | O que faz | Para onde vai depois |
|---|---|---|---|
| **`dsa_tool_busca`** | AgenteDSA1 | Pesquisa na web pelo DuckDuckGo | Volta ao AgenteDSA1 |
| **`dsa_tool_wikipedia`** | AgenteDSA2 | Consulta artigos da Wikipedia com palavras-chave curtas | Volta ao AgenteDSA2 |
| **`dsa_tool_resposta_final`** | Os dois | Não pesquisa nada: recebe o texto pronto e o entrega como resposta | Decisão humana |

**Por que "responder" também é uma ferramenta?** Porque o agente sempre responde escolhendo uma ferramenta. Assim, o fluxo reconhece com clareza a diferença entre *"ainda preciso pesquisar"* e *"já posso responder"*.

---

## A evolução do código, em oito etapas

O notebook começa com uma pergunta simples ao LLM e termina em um sistema multi-agente. A pergunta é sempre a mesma: muda **o que o sistema consegue fazer com ela**.

![As oito etapas do código e o que ainda falta em cada uma](imagens/evolucao-explicada.svg)

| Etapa | O que acrescenta | Peça principal |
|---|---|---|
| [**1. LLM sozinho**](#etapa-1--o-llm-sozinho) | O ponto de partida, e a limitação | `ollama.chat` |
| [**2. Ferramentas**](#etapa-2--as-ferramentas) | Acesso à internet | `@tool` |
| [**3. Decisão em JSON**](#etapa-3--o-llm-escolhe-a-ferramenta) | O LLM indica qual ferramenta usar | `prompt` e `format = "json"` |
| [**4. Classe do agente**](#etapa-4--a-estrutura-do-agente) | Um formato padrão para cada ação | `DSAAgent` |
| [**5. Memória e execução**](#etapa-5--memória-e-execução) | O agente considera o que já encontrou | `dsa_memoria_agente`, `dsa_executa_agente` |
| [**6. Componentes do grafo**](#etapa-6--os-componentes-do-graph-workflow) | Estado, nós e edges | `State`, `dsa_agente_node`, `dsa_edges_condicionais` |
| [**7. Grafo com 1 agente**](#etapa-7--o-grafo-com-um-agente) | O fluxo funcionando sozinho | `StateGraph` |
| [**8. Multi-agente + humano**](#etapa-8--multi-agente-e-human-in-the-loop) | Segunda fonte e supervisão | `AgenteDSA2`, `dsa_human_edges` |

---

### Etapa 1 — O LLM sozinho

**O que faz.** Envia a pergunta direto ao `llama3.2`, sem nenhuma ajuda.

**O que acontece.** Ele não sabe responder, pois os dados com que foi treinado são anteriores à eleição. Isso é proposital: a pergunta foi escolhida para testar se os agentes resolvem essa limitação.

📸 **No notebook:** a pergunta e a resposta do modelo, que se declara atualizado até dezembro de 2023.

![Pergunta enviada ao llama3.2 e resposta informando que ele não tem o dado](imagens/nb_1_llm_sozinho.png)

---

### Etapa 2 — As ferramentas

**O que acrescenta.** Acesso ao mundo externo. No LangGraph, **ferramentas são funções externas que os nós do grafo podem chamar** para tarefas como buscar na web, usar APIs ou manipular dados.

**Como o código faz.** O `@tool` transforma uma função Python comum em ferramenta. O texto entre aspas triplas é importante: **é por essa descrição que o LLM entende para que a ferramenta serve**.

📸 **No notebook:** as duas primeiras ferramentas. A busca, testada sozinha, já encontra a informação que faltava ao LLM.

![Definição das ferramentas de busca e de resposta final](imagens/nb_2_ferramentas.png)

**O que ainda falta.** Quem chamou a ferramenta foi o programador. O LLM ainda não sabe que ela existe.

---

### Etapa 3 — O LLM escolhe a ferramenta

**O que acrescenta.** A decisão. O `prompt` apresenta as ferramentas e define as regras: usar uma por vez e responder sempre no mesmo formato.

```json
{"name": "dsa_tool_busca", "parameters": {"q": "eleição presidencial nos EUA 2024"}}
```

Em linguagem simples, o LLM diz: *"use a busca e pesquise por este texto"*. Ele **não executa** a ferramenta, apenas indica qual usar. Quem executa é o código Python.

📸 **No notebook:** o LLM escolhe a busca e o código extrai o texto a pesquisar.

![O LLM responde em JSON com a ferramenta escolhida e o código extrai o parâmetro](imagens/nb_3_decisao_json.png)

**O que ainda falta.** O resultado já seria possível, mas cada passo foi escrito e executado à mão. É uma aplicação **estática**. Para que o agente decida o caminho, falta um **fluxo de decisão**, e é aí que entra o LangGraph.

---

### Etapa 4 — A estrutura do agente

**O que acrescenta.** Um formato padrão. A classe `DSAAgent` funciona como uma **ficha** preenchida a cada ação:

| Campo | O que guarda | Exemplo |
|---|---|---|
| `tool_name` | Qual ferramenta usar | `dsa_tool_busca` |
| `tool_input` | O que enviar a ela | `{'q': 'eleição presidencial nos EUA 2024'}` |
| `tool_output` | O que ela devolveu | `None` até ser executada |

O método `from_llm` lê o JSON do LLM e preenche a ficha. Se a resposta vier fora do formato, o erro aparece na hora.

**Por que uma classe?** Para separar a lógica do agente da execução do grafo, organizar o fluxo de decisão e facilitar o reaproveitamento.

📸 **No notebook:**

![Classe DSAAgent com os campos tool_name, tool_input e tool_output](imagens/nb_4_classe_agente.png)

---

### Etapa 5 — Memória e execução

**O que acrescenta.** A capacidade de usar o que já foi encontrado. Um LLM não se lembra da chamada anterior: tudo o que ele precisa saber deve ser enviado de novo.

| Função | O que faz |
|---|---|
| `dsa_memoria_agente` | Transforma as ações concluídas em mensagens (*"usei esta ferramenta"* → *"ela devolveu isto"*) e acrescenta um lembrete da pergunta original |
| `dsa_executa_agente` | Reúne instruções, conversa, pergunta e memória, consulta o LLM e devolve uma ficha `DSAAgent` |

**Curto e longo prazo:**

| Tipo | O que é | Neste projeto |
|---|---|---|
| **Curto prazo** | Vale durante uma execução, como um bloco de notas | ✅ Usada: o Estado e a `dsa_memoria_agente` |
| **Longo prazo** | Permanece entre execuções, em um banco de dados, por exemplo | ❌ Não implementada: ao reiniciar, o sistema não se lembra de nada |

---

### Etapa 6 — Os componentes do Graph Workflow

**O que acrescenta.** As peças do LangGraph.

> **Graph Workflow** é a estrutura que define como as interações fluem entre os nós do grafo. Ele representa a lógica do agente como um **grafo direcionado**: cada nó executa uma função, e cada aresta define para onde é possível ir depois.

*Analogia:* uma repartição em que **uma prancheta passa de mesa em mesa**. Cada mesa faz sua parte e anota na prancheta, e as placas indicam a próxima mesa.

![As peças do Graph Workflow, o que muda no Estado a cada nó e a diferença entre edge fixa e condicional](imagens/graph-workflow-explicado.svg)

| Componente | O que é | Na analogia |
|---|---|---|
| **Estado** (*State*) | A estrutura de dados que mantém o contexto ao longo da execução | A prancheta |
| **Nó** (*Node*) | Uma unidade de processamento: executa uma função e pode modificar o Estado | A mesa |
| **Nó especializado** | O nó que executa as ferramentas | A mesa das ferramentas |
| **Aresta** (*Edge*) | A ligação entre dois nós, fixa ou condicional | A placa |

#### Estado

Tem quatro campos: a pergunta (`user_q`), a conversa anterior (`chat_history`), a ação mais recente do agente (`lst_res`) e a resposta entregue (`output`).

📸 **No notebook:** a definição do Estado e um exemplo preenchido.

![Classe State e um exemplo com a pergunta, o histórico e a última ação do agente](imagens/nb_6_estado.png)

#### Nó do agente × nó especializado

- **`dsa_agente_node` decide.** Consulta o LLM e anota qual ferramenta quer usar.
- **`dsa_agente_node_tool` executa.** Identifica a ferramenta pedida, extrai e valida os dados, aciona a ferramenta e guarda o resultado.

O mesmo `dsa_agente_node_tool` atende **todas** as ferramentas. Como o LLM nem sempre usa o mesmo nome para o parâmetro, ele aceita variações: `q`, `text`, `texto` e `texto de entrada`.

#### Edges condicionais

Definem **na hora** qual será o próximo nó, com base no Estado. Aqui a regra é direta: o próximo nó é a ferramenta que o agente escolheu.

📸 **No notebook:** no teste, o agente havia escolhido a busca, então o próximo nó é `dsa_tool_busca`.

![Função dsa_edges_condicionais e seu teste](imagens/nb_6_edges.png)

---

### Etapa 7 — O grafo com um agente

**O que acrescenta.** As peças montadas. A partir daqui, o programador não chama cada passo: o grafo conduz o fluxo.

```python
workflow = StateGraph(State)                                        # cria o grafo com o Estado
workflow.add_node(node = "AgenteDSA", action = dsa_agente_node)     # adiciona o agente
workflow.set_entry_point(key = "AgenteDSA")                         # define por onde começar
workflow.add_conditional_edges(source = "AgenteDSA",
                               path = dsa_edges_condicionais)       # o agente escolhe o caminho
g = workflow.compile()                                              # deixa pronto para executar
```

*Trecho resumido: o notebook também adiciona os nós das ferramentas e as edges fixas.*

📸 **O desenho gerado pelo próprio LangGraph.** A linha contínua é uma edge fixa, e a tracejada é condicional. O ciclo entre `AgenteDSA` e `dsa_tool_busca` permite pesquisar mais de uma vez antes de responder.

![Grafo com um agente, a busca e a resposta final](imagens/nb_7_grafo_1_agente.png)

📸 **A execução, com um resultado que merece atenção:**

![Execução do grafo com um agente, em que o modelo responde incorretamente](imagens/nb_7_execucao_1_agente.png)

> ⚠️ **O fluxo funcionou, mas a resposta está errada.** O agente pesquisou e, mesmo assim, afirmou que Kamala Harris foi eleita. Na execução seguinte, com a mesma pergunta, acertou. Pesquisar reduz os erros, mas **não os elimina**, e o texto errado soa tão confiante quanto o certo. É um bom argumento para a etapa 8.

---

### Etapa 8 — Multi-agente e Human-in-the-Loop

**O que acrescenta.** Três novidades: a ferramenta da Wikipedia, um segundo agente e uma pessoa no circuito.

> **Configuração multi-agente** é o uso de vários agentes em um único grafo para resolver tarefas complexas. Cada agente pode ter um papel específico.

📸 **O grafo completo, gerado pelo LangGraph:**

![Grafo com dois agentes, três ferramentas, o nó Human e o fim](imagens/nb_8_grafo_multiagente.png)

**Por que tantas linhas tracejadas?** O código não informa ao LangGraph quais são os destinos de cada edge condicional, então ele desenha **todos os destinos possíveis**. Na prática, o fluxo segue o caminho da [arquitetura](#visão-geral), no início deste README.

**E o nó `Human`?** Ele existe no grafo, mas sua função está vazia e o fluxo não passa por ele. Quem faz a pergunta à pessoa é a edge `dsa_human_edges`, logo após a resposta final.

📸 **A execução completa.** Procure as duas linhas *"Devo continuar? [s/n]"*: na primeira, `s` aciona o AgenteDSA2; na segunda, `n` encerra.

![Execução do sistema com dois agentes e duas decisões humanas](imagens/nb_8_execucao_final.png)

**O que observar.** O AgenteDSA2 consultou a Wikipedia, mas manteve o mesmo texto do AgenteDSA1 e mudou apenas a fonte citada. Nesta execução, o segundo agente não acrescentou conteúdo novo.

---

## Human-in-the-Loop (Humano no Circuito)

> No LangGraph, **Human-in-the-Loop** é a integração de intervenções humanas em fluxos automatizados, permitindo **decisões, validações ou correções** em etapas críticas. É útil em aplicações com LLMs, em que a precisão é essencial e um erro pode ter consequências significativas.

*Analogia:* o piloto automático conduz o avião, mas há um piloto na cabine que pode intervir.

![O funcionamento da pausa, os três padrões de intervenção humana e a comparação entre input e interrupt](imagens/human-in-the-loop-explicado.svg)

### Como foi feito aqui

📸 **No notebook:** a função pergunta, lê a resposta e devolve o próximo nó.

![Função dsa_human_edges, que pergunta à pessoa se deve continuar](imagens/nb_8_human_in_the_loop.png)

### Três formas de incluir uma pessoa no fluxo

| Padrão | Como funciona |
|---|---|
| **Aprovar ou rejeitar** | O sistema pausa antes de uma ação crítica. Se a pessoa rejeitar, o fluxo pode seguir outro caminho. **É o mais próximo deste projeto** |
| **Revisar e editar o estado** | A pessoa corrige erros ou acrescenta informações antes de o fluxo continuar |
| **Solicitar entrada** | O sistema pede uma informação adicional ou um esclarecimento |

### O recurso nativo do LangGraph

Este projeto usa o `input()` do Python, suficiente para entender o conceito. Para aplicações reais, o LangGraph oferece:

- **`interrupt`** — pausa a execução em um ponto específico, mostra informações à pessoa e retoma com a resposta dela.
- **Checkpoints** — salvam o Estado em pontos do fluxo, como em um jogo salvo. Assim, ele pode ser pausado e retomado depois.

---

## Como rodar

**1. Instale o Ollama** ([ollama.com/download](https://ollama.com/download)) e baixe o modelo:

```bash
ollama pull llama3.2
```

**2. Crie o ambiente e instale as bibliotecas**, a partir da pasta do projeto:

```bash
conda create --name agenticaidsaec2 python=3.12
conda activate agenticaidsaec2
conda install pip
pip install -r requirements.txt
```

**3. Abra o notebook** e execute as células na ordem:

```bash
jupyter notebook
```

> - O Ollama precisa estar em execução. A internet é usada pelas buscas e para gerar o desenho dos grafos.
> - Na última execução, o notebook **fica esperando**: digite `s` ou `n` e pressione Enter.
> - As respostas podem variar a cada execução.

---

## Ajustes de compatibilidade

| Ponto | O que acontece | Como foi resolvido |
|---|---|---|
| **Busca no DuckDuckGo** | O LangChain usa o pacote `duckduckgo_search`, descontinuado e renomeado para `ddgs` | O arquivo local [`duckduckgo_search.py`](duckduckgo_search.py) redireciona as chamadas antigas para o `ddgs` |
| **Wikipedia** | O site limita (erro 429) quem usa a identificação padrão da biblioteca | O notebook define uma identificação própria com `wikipedia.set_user_agent(...)` |
| **Lembrete da memória** | O texto citava uma ferramenta inexistente (`final_answer`), e o grafo terminava sem resposta | Corrigido para `dsa_tool_resposta_final` |

---

## Limitações

- **O modelo pode errar mesmo depois de pesquisar**, como na etapa 7. Confira sempre a resposta e a fonte, que também é escrita pelo LLM.
- **A pessoa decide se o fluxo continua, mas não corrige a resposta.** Ao digitar `n`, a última resposta é mantida, mesmo que esteja errada.
- **O agente só enxerga o resultado mais recente.** Cada nó substitui o conteúdo de `lst_res` em vez de acumular. Por isso, a regra que forçaria a resposta final após o uso de todas as ferramentas não chega a ser acionada.
- **O fluxo depende do formato do LLM.** Um JSON inválido ou uma ferramenta inexistente interrompe a execução.
- **Não há memória de longo prazo**: cada execução começa do zero.

**Evoluções possíveis:** acumular os resultados no Estado, adotar `interrupt` com checkpoints, permitir que a pessoa edite a resposta e testar um modelo maior.

---

## Arquivos do projeto

| Arquivo | Conteúdo |
|---|---|
| [`EstudoCaso2.ipynb`](EstudoCaso2.ipynb) | O projeto completo, com código, explicações e resultados |
| [`duckduckgo_search.py`](duckduckgo_search.py) | Camada de compatibilidade com o `ddgs` |
| [`requirements.txt`](requirements.txt) · [`LEIAME.txt`](LEIAME.txt) | Bibliotecas e roteiro de execução |
| [`arquitetura-linkedin.svg`](arquitetura-linkedin.svg) · [`.png`](arquitetura-linkedin.png) | O desenho da arquitetura |
| [`imagens/`](imagens) | Os desenhos explicativos (`.svg`), os recortes do notebook (`nb_*.png`) e o [print completo](imagens/jupyter_notebook.png) |

---

## Glossário

| Termo | Em uma linha |
|---|---|
| **Agente de IA** | Programa que usa um LLM para decidir e agir, podendo chamar ferramentas. |
| **Checkpoint** | Registro do Estado que permite pausar e retomar o fluxo. |
| **Edge (aresta)** | Ligação entre dois nós. Pode ser fixa ou condicional. |
| **Estado (*State*)** | Dados compartilhados pelos nós durante a execução. |
| **Ferramenta (*tool*)** | Função que o agente pode acionar, como uma busca na web. |
| **Grafo** | Conjunto de nós ligados por arestas. |
| **Human-in-the-Loop** | Participação de uma pessoa em pontos de decisão do fluxo. |
| **`interrupt`** | Função do LangGraph que pausa o fluxo à espera de uma pessoa. |
| **JSON** | Formato de texto usado para trocar dados entre programas. |
| **LangGraph** | Biblioteca Python para criar agentes como grafos. |
| **LLM** | Modelo de linguagem: o "cérebro" dos agentes. |
| **Multi-agente** | Sistema com mais de um agente, cada um com seu papel. |
| **Node (nó)** | Etapa do grafo que executa uma função. |
| **Ollama** | Programa que executa LLMs open-source no próprio computador. |
| **Prompt** | Instruções enviadas ao LLM. |
| **Workflow** | O fluxo de trabalho: a ordem e as regras das etapas. |
