# Sistema RAG Multi-Agente com FastAPI e React

Este projeto implementa um sistema Retrieval-Augmented Generation (RAG) robusto, utilizando múltiplos agentes e orquestração com `langgraph`. O backend é construído com FastAPI para processamento de documentos, construção de retrievers e gerenciamento de comunicação WebSocket. O frontend é uma aplicação React para interação via chat. O Ollama é usado para hospedar os Large Language Models (LLMs) localmente.

---

## 1. Backend (FastAPI)

O backend é o coração do sistema RAG, responsável por processar documentos, construir o retriever, orquestrar os agentes e gerenciar a comunicação WebSocket com o frontend.

### 1.1 `config_layer.py`

Este arquivo define as configurações globais para a aplicação.

-   **`Settings`**: Uma classe que agrupa todas as constantes configuráveis, como diretórios, limites de tamanho de arquivo, tipos de arquivo permitidos, URLs do Ollama, modelos e pesos para o retriever.
-   **`logger`**: Um objeto de logger configurado para registrar informações e depuração em toda a aplicação.
-   **`OllamaClient`**: Uma classe simples para centralizar a URL base do Ollama, facilitando a interação com a API do Ollama.

### 1.2 `document_processor.py`

Este módulo é responsável por ingerir e pré-processar documentos.

-   **`DocumentProcessor`**:
    -   Inicializa com configurações de cache e opções do `docling` para conversão de documentos. O `docling` é usado para converter PDFs (com OCR e reconhecimento de estrutura de tabela) e outros formatos para Markdown.
    -   `_validate_file_list_size`: Garante que o tamanho total dos arquivos não exceda um limite configurado.
    -   `process_files`: O método principal que itera sobre uma lista de arquivos. Para cada arquivo:
        -   Calcula um hash do conteúdo para verificar o cache.
        -   Se o arquivo estiver no cache e o cache for válido (não muito antigo e com hash correspondente), carrega os chunks do cache.
        -   Caso contrário, processa o arquivo:
            -   Converte o arquivo para Markdown usando `docling`.
            -   Divide o conteúdo Markdown em chunks (documentos menores) usando `MarkdownHeaderTextSplitter` da `langchain_text_splitters`, baseando-se em cabeçalhos (H1, H2).
            -   Adiciona metadados aos chunks, como `source` e `last_modified`.
            -   Salva os chunks no cache para processamento futuro mais rápido.
            -   Garante que apenas chunks únicos sejam adicionados à lista final.
    -   `_generate_hash`, `_save_to_cache`, `_load_from_cache`, `_is_cache_valid`: Métodos auxiliares para gerenciar o caching de documentos processados.

### 1.3 `retriever_builder.py`

Este módulo constrói um retriever híbrido para recuperar documentos relevantes.

-   **`RetrieverBuilder`**:
    -   Inicializa com `OllamaEmbeddings`, que se conecta ao modelo de embedding do Ollama (`nomic-embed-text`) para gerar representações vetoriais dos textos.
    -   `build_hybrid_retriever`:
        -   Recebe uma lista de objetos `Document` (chunks processados).
        -   Cria um `BM25Retriever` (busca por palavras-chave) a partir dos documentos.
        -   Cria um `Chroma` vector store a partir dos documentos e embeddings do Ollama. O ChromaDB é usado para armazenamento e busca vetorial, persistindo os dados em um diretório configurado.
        -   Converte o vector store em um `vector_retriever` (busca semântica) configurado com um `k` específico (número de documentos a retornar).
        -   Combina os dois retrievers em um `EnsembleRetriever` (retriever híbrido), usando pesos configuráveis para determinar a importância de cada método de busca. Isso permite que o sistema aproveite tanto a precisão da busca por palavras-chave quanto a compreensão contextual da busca vetorial.

### 1.4 `langgraph_multi_agent.py`

Este arquivo contém a implementação de um agente de relevância que classifica se um documento é capaz de responder a uma pergunta.

-   **`RelevanceChecker`**:
    -   Utiliza um modelo Ollama (`llama3.1:8b` ou similar) para classificar a relevância de um conjunto de documentos em relação a uma pergunta.
    -   `check`:
        -   Invoca o retriever para obter os `k` documentos mais relevantes para a `question`.
        -   Constrói um prompt que inclui a `question` e o conteúdo dos `top_docs`.
        -   Envia o prompt ao LLM do Ollama para obter uma classificação (`CAN_ANSWER`, `PARTIAL`, `NO_MATCH`).
        -   Processa a resposta do LLM, garantindo que a saída seja um dos rótulos válidos.

### 1.5 `research_agent.py`

Este agente é responsável por gerar uma resposta preliminar (rascunho) com base em um conjunto de documentos fornecidos.

-   **`ResearchAgent`**:
    -   Conecta-se a um modelo Ollama para geração de texto.
    -   `_generate_prompt`: Cria um prompt instruindo o LLM a responder a uma `question` usando apenas o `context` fornecido, sem inventar informações.
    -   `generate_answer`:
        -   Combina o conteúdo dos `documents` em um único `context`.
        -   Envia o prompt com a `question` e o `context` para o LLM.
        -   Retorna o `draft_answer` gerado pelo LLM.

### 1.6 `varification_agent.py`

Este agente verifica a precisão e a fundamentação da resposta gerada pelo `ResearchAgent`.

-   **`VerificationAgent`**:
    -   Utiliza um modelo Ollama para analisar a `answer` em relação ao `context`.
    -   `_generate_prompt`: Constrói um prompt detalhado que pede ao LLM para avaliar a `answer` em termos de:
        -   Suporte pelo contexto (`YES`/`NO`).
        -   Alegações não suportadas.
        -   Contradições.
        -   Relevância.
        -   Detalhes adicionais.
    -   `_parse_verification_response`: Analisa a resposta formatada do LLM para extrair os pontos de verificação em um dicionário.
    -   `_format_verification_report`: Converte o dicionário de verificação em uma string legível para o relatório final.
    -   `check_answer`:
        -   Combina o conteúdo dos `documents` em um `context`.
        -   Envia a `answer` e o `context` ao LLM para verificação.
        -   Analisa a resposta do LLM e formata um `verification_report`.

### 1.7 `agent_workflow.py`

Este é o orquestrador dos agentes, utilizando `langgraph` para definir um fluxo de trabalho de múltiplas etapas.

-   **`AgentState`**: Um `TypedDict` que define o estado do grafo, incluindo `question`, `documents`, `draft_answer`, `verification_report`, `is_relevant`, `retriever` e `retry_count`.
-   **`AgentWorkflow`**:
    -   `_build_workflow`:
        -   Define os nós do grafo: `check_relevance`, `research`, `verify`.
        -   Define o ponto de entrada (`set_entry_point`) como `check_relevance`.
        -   Define as arestas condicionais (`add_conditional_edges`):
            -   Após `check_relevance`: se relevante, vai para `research`; caso contrário, finaliza (`END`).
            -   Após `verify`: se a verificação indicar a necessidade de re-pesquisa (e o número de retries não for excedido), volta para `research`; caso contrário, finaliza.
        -   Define as arestas diretas (`add_edge`): `research` sempre leva a `verify`.
        -   Compila o fluxo de trabalho.
    -   `_check_relevance_step`: Executa o `RelevanceChecker`. Se os documentos não forem relevantes, define `is_relevant` como `False` e uma `draft_answer` indicando a irrelevância.
    -   `_decide_after_relevance_check`: Decide se o fluxo continua para `research` ou termina.
    -   `_research_step`: Executa o `ResearchAgent` para gerar um `draft_answer`. Inclui lógica de re-tentativa (`retry_count`) para pesquisa.
    -   `_verification_step`: Executa o `VerificationAgent` para gerar um `verification_report` sobre o `draft_answer`.
    -   `_decide_next_step_after_verification`: Analisa o `verification_report`. Se a resposta não for suportada, relevante ou contiver contradições/alegações não suportadas, e houver retries disponíveis, redireciona para `re_research` (voltar ao passo de `research`). Caso contrário, o fluxo é finalizado.
    -   `full_pipeline`: O método principal para executar o workflow:
        -   Recupera documentos iniciais usando o `retriever`.
        -   Cria o `initial_state` para o grafo.
        -   Invoca o `compiled_workflow` com o estado inicial.
        -   Retorna a `answer` final e o `verification_report`.

#### Processo RAG e Operação Detalhada:

1.  **Início (`full_pipeline`):**
    -   A `question` do usuário e o `retriever` são recebidos.
    -   O retriever (híbrido BM25 + vetorial) é invocado para buscar os documentos mais relevantes do conjunto previamente processado.
    -   O estado inicial do grafo (`AgentState`) é preenchido com a questão, os documentos recuperados e outros valores padrão.

2.  **`check_relevance` (Nó 1):**
    -   O `RelevanceChecker` é invocado com a `question` e o `retriever`.
    -   Ele busca os top-K documentos novamente (ou usa os já passados no estado) e os envia a um LLM (Ollama) para classificar se eles podem responder à pergunta (`CAN_ANSWER`, `PARTIAL`, `NO_MATCH`).
    -   **Decisão:** Se a classificação for "NO_MATCH" ou a relevância for baixa, o fluxo é encerrado imediatamente, informando ao usuário que a pergunta é irrelevante ou não pode ser respondida com os documentos. Se for "CAN_ANSWER" ou "PARTIAL", o fluxo avança para `research`.

3.  **`research` (Nó 2):**
    -   Se a pergunta for considerada relevante, o `ResearchAgent` é ativado.
    -   Ele recebe a `question` e os `documents` (chunks relevantes) do estado.
    -   Um prompt é construído instruindo um LLM (Ollama) a gerar um `draft_answer` (resposta preliminar) exclusivamente com base no `context` fornecido pelos documentos.
    -   O `draft_answer` e o `retry_count` são atualizados no estado. O `retry_count` é um mecanismo para limitar tentativas de pesquisa em caso de problemas.

4.  **`verify` (Nó 3):**
    -   O `VerificationAgent` entra em ação para avaliar a qualidade do `draft_answer` gerado.
    -   Ele recebe o `draft_answer` e os `documents` originais.
    -   Um prompt detalhado é enviado a um LLM (Ollama) para verificar a resposta em vários aspectos: se é suportada pelo contexto, se contém alegações não suportadas, contradições e se é relevante.
    -   O LLM retorna um `verification_report` estruturado.

5.  **Decisão Pós-Verificação (`_decide_next_step_after_verification`):**
    -   O sistema analisa o `verification_report`.
    -   **Cenário 1 (Re-pesquisa):** Se o relatório indicar que a resposta não é totalmente suportada, contém problemas, ou é considerada não relevante, e o `retry_count` ainda não atingiu o limite (e.g., 2), o fluxo é redirecionado de volta ao nó `research`. Isso permite que o `ResearchAgent` tente gerar uma resposta melhor, talvez com uma compreensão mais aprofundada ou uma nova iteração.
    -   **Cenário 2 (Finalização):** Se o `verification_report` for satisfatório (resposta suportada, sem contradições, relevante) OU se o número máximo de retries para pesquisa tiver sido atingido, o fluxo é finalizado (`END`). O `final_answer` (que é o `draft_answer` atual) e o `verification_report` são retornados ao usuário.

Este design de múltiplos agentes e etapas condicionais permite um RAG mais robusto, onde as respostas não são apenas recuperadas e geradas, mas também validadas para garantir maior precisão e confiabilidade.

### 1.8 `websocket_rag.py`

Este é o módulo principal do FastAPI que configura o endpoint WebSocket.

-   **Inicialização RAG (`_initialize_rag_components`):**
    -   Chamado na inicialização do servidor.
    -   Lê documentos de um diretório `./service/documents`.
    -   Usa `DocumentProcessor` para processar e chunkar os documentos.
    -   Usa `RetrieverBuilder` para construir o `_retriever` híbrido.
    -   Inicializa o `_agent_workflow`.
    -   **Erro de Inicialização:** Se qualquer etapa falhar (ex: Ollama não rodando, documentos ausentes), as variáveis `_retriever` e `_agent_workflow` permanecerão `None`, desabilitando o serviço RAG.
-   **`@router.websocket("/chat")`:**
    -   Define o endpoint WebSocket.
    -   Ao conectar:
        -   Verifica se o sistema RAG foi inicializado com sucesso. Se não, envia uma mensagem de erro e fecha a conexão.
        -   Envia uma mensagem de boas-vindas ao cliente.
    -   **Loop principal:**
        -   Recebe uma `question` do cliente.
        -   Envia uma mensagem de "Processing..." ao cliente.
        -   Invoca o `_agent_workflow.full_pipeline` com a `question` e o `_retriever`.
        -   Envia a `final_response` (contendo a resposta e o relatório de verificação) de volta ao cliente.
        -   Lida com `WebSocketDisconnect` e outras exceções.

### 1.9 `main.py`

O ponto de entrada da aplicação FastAPI.

-   Cria a instância do FastAPI.
-   Inclui o `websocket_rag.router` para registrar o endpoint WebSocket.
-   `/health` endpoint: Um endpoint simples para verificar se a API está funcionando e se o sistema RAG foi inicializado.

---

## 2. Frontend (React)

O frontend é uma aplicação React que fornece uma interface de chat para interagir com o sistema RAG.

### 2.1 `Chat.js`

Este componente React gerencia o estado da interface do chat e a comunicação WebSocket.

---

## 3. Ollama

Ollama é uma ferramenta para executar modelos de linguagem grandes (LLMs) localmente. Ele é essencial para o funcionamento deste sistema, pois o backend se comunica com ele para todas as operações de LLM (geração de embeddings, classificação de relevância, pesquisa e verificação).

### Modelos Necessários:

Para que a aplicação funcione corretamente, você precisará baixar os seguintes modelos via Ollama:

-   `llama3.1:8b` (ou similar): Usado pelos agentes de Research e Verification, e pelo RelevanceChecker. Você pode ajustar o modelo em `config_layer.py`.
-   `nomic-embed-text`: Usado para gerar embeddings nos `RetrieverBuilder`.

---

## Como Instalar e Rodar a Aplicação

Siga os passos abaixo para configurar e executar o projeto.

### Pré-requisitos

-   **Python 3.9+**: Instale Python se ainda não tiver.
-   **Node.js e npm/yarn**: Necessário para o frontend React.
-   **Ollama**:
    -   Baixe e instale o Ollama em sua máquina: [https://ollama.com/download](https://ollama.com/download)
    -   Após a instalação, abra seu terminal e baixe os modelos necessários:

    ```bash
    ollama pull llama3.1:8b
    ollama pull nomic-embed-text
    ```
    Certifique-se de que o servidor Ollama esteja rodando (geralmente ele inicia automaticamente após a instalação).

### Configuração do Backend

1.  **Clone o repositório** (se ainda não o fez):

    ```bash
    git clone <url_do_seu_repositorio>
    cd <nome_do_seu_repositorio>
    ```

2.  **Crie e ative um ambiente virtual**:

    ```bash
    python -m venv venv
    # No Windows
    .\venv\Scripts\activate
    # No macOS/Linux
    source venv/bin/activate
    ```

3.  **Instale as dependências do backend**:
    Certifique-se de que o arquivo `requirements.txt` está na raiz do seu projeto.

    ```bash
    pip install -r requirements.txt
    ```

4.  **Crie a pasta de documentos**:
    Dentro da pasta `service`, crie uma pasta chamada `documents`.

    ```bash
    mkdir service/documents
    ```
    Coloque seus arquivos PDF, DOCX, TXT, MD que deseja que o RAG processe dentro desta pasta.

5.  **Inicie o servidor FastAPI**:
    Certifique-se de que você está no diretório raiz do projeto (onde `main.py` e a pasta `service` estão).

    ```bash
    uvicorn main:app --reload
    ```
    Você deverá ver logs indicando que o servidor FastAPI está rodando e que o sistema RAG está inicializando e processando seus documentos. Se houver erros na inicialização do RAG (ex: Ollama não rodando), verifique a saída do console.

### Configuração do Frontend

1.  **Navegue para a pasta do frontend**:
    Assumindo que seu `Chat.js` e outros arquivos React estão em uma pasta chamada `frontend` na raiz do projeto.

    ```bash
    cd frontend
    ```

2.  **Instale as dependências do frontend**:

    ```bash
    npm install
    # ou
    yarn install
    ```

3.  **Inicie a aplicação React**:

    ```bash
    npm start
    # ou
    yarn start
    ```
    Isso abrirá a aplicação React em seu navegador (geralmente em `http://localhost:3000`).

### Interagindo com a Aplicação

Com o backend e o frontend rodando, abra seu navegador em `http://localhost:3000`.

Você verá a interface do chat. O status deve mudar para "Conectado" se a conexão WebSocket com o FastAPI for bem-sucedida.

Digite suas perguntas na caixa de texto e clique em "Enviar".

O backend processará sua pergunta através do pipeline RAG multi-agente e a resposta será exibida no chat.