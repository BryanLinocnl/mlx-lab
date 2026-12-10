# MLX Lab

**Bancada local e remota para experimentar, treinar, especializar e testar modelos de linguagem.** Crie projetos pelo navegador, execute o trabalho no seu computador ou em um servidor SSH, acompanhe a validação e use o modelo resultante em um Playground com diagnóstico.

O objetivo é tornar reproduzível uma metodologia de desenvolvimento de modelos: escolher a tarefa, selecionar os dados e a arquitetura, treinar, avaliar, testar em conversa e comparar versões. Não é necessário escrever um script de treino para cada experimento.

> Estado: projeto experimental (v0.1). O nome MLX Lab não significa que o motor de treino utiliza o framework Apple MLX: nesta versão, o gerador usa PyTorch, Transformers e PEFT em CPU. Leia as limitações antes de treinar modelos grandes.

## Sumário

- [Começar rapidamente](#começar-rapidamente)
- [Como o framework funciona](#como-o-framework-funciona)
- [Treino do zero e pós-treino](#treino-do-zero-e-pós-treino)
- [Datasets: guia para pessoas e IAs](#datasets-guia-para-pessoas-e-ias)
- [Configurações de treino](#configurações-de-treino)
- [Máquinas remotas](#máquinas-remotas)
- [Playground e diagnóstico](#playground-e-diagnóstico)
- [llama.cpp e GGUF](#llamacpp-e-gguf)
- [Avaliação e interpretação dos resultados](#avaliação-e-interpretação-dos-resultados)
- [Arquivos e manutenção](#arquivos-e-manutenção)
- [Contribuições](#contribuições)

## Começar rapidamente

### Requisitos

- macOS ou Linux (Windows nativo ainda não foi validado).
- Rust com Cargo, edição 2024 (Rust 1.85 ou posterior).
- Python 3.10+ com `venv` e `pip`; Python 3.12 é uma boa opção para o motor generativo.
- OpenSSH para administrar executores remotos.
- Espaço em disco, RAM e internet para baixar dependências, modelos e datasets.

No terminal:

```sh
git clone https://github.com/BryanLinocnl/mlx-lab.git
cd mlx-lab
cargo run --locked
```

Abra **http://127.0.0.1:8787**. O servidor web escuta apenas no loopback. Não exponha o painel à internet: ele é uma ferramenta de uso pessoal, não um serviço multiusuário autenticado.

### Primeiro experimento sem baixar um modelo grande

1. Escolha **Neste computador → Novo projeto**.
2. Dê um nome e informe uma pasta absoluta de destino, por exemplo `~/mlx-experimentos` (o executor expande o til e cria pastas inexistentes).
3. Escolha **Treinar do zero → Classificador de respostas → Conversas de exemplo**.
4. Selecione **Número fixo de épocas** e informe 5.
5. Crie o projeto, clique em **Iniciar** e, após concluir, abra o **Playground**. Teste “Oi”, “Obrigado” e “Tchau”.

Esse motor escolhe respostas conhecidas: é um teste operacional, **não um LLM**. Para geração livre, selecione Transformer gerador de texto. Na primeira execução generativa, o executor prepara um ambiente Python isolado automaticamente. O download pode levar alguns minutos.

## Como o framework funciona

```mermaid
flowchart LR
  U[Painel / Playground] --> R[Servidor Rust / Axum]
  R --> P[Executor Python local]
  R --> S[Executor Python via SSH]
  P --> A[Dataset e catálogo]
  S --> A
  A --> T[Classificador ou Transformer]
  T --> V[Validação e checkpoints]
  V --> I[Transformers / llama.cpp]
  I --> U
```

O servidor Rust entrega a interface HTML, CSS e JavaScript e encaminha as operações ao executor selecionado. O executor mantém um catálogo SQLite e cria uma pasta por projeto. Cada treino roda em um processo separado, com checkpoints publicados atomicamente. O painel consulta telemetria e progresso a cada 2 segundos; não precisa manter a página aberta para o treino continuar.

### Fluxo recomendado

1. **Defina a capacidade:** classificação de intenção, conversa, programação, produção de texto num domínio etc.
2. **Estabeleça uma prova de qualidade:** perguntas inéditas, respostas esperadas ou testes funcionais.
3. **Escolha o motor e dados** adequados à capacidade. Compare com a base original antes de adaptar.
4. **Treine um piloto**, verifique consumo de recursos e perda de validação.
5. **Compare checkpoints** no Playground e preserve uma versão de referência.
6. **Identifique regressões**, melhore o dataset ou a arquitetura e repita. Correções diretas de tensores exigem investigação externa e testes; não existe um editor causal automático de pesos.

## Treino do zero e pós-treino

| Motor | Como aprende | Melhor uso |
|---|---|---|
| Classificador de respostas | Regressão softmax, SGD, palavras e fragmentos | Classes fechadas, intenções, roteamento sem execução automática de ações |
| Transformer gerador de texto | GPT-2 causal do zero ou adaptação de uma base com LoRA | Perguntas abertas, instruções, diálogos e código |

### Treinar do zero

O Transformer inicializa pesos novos e aprende um tokenizer BPE ByteLevel somente com os exemplos de treino. O objetivo implementado é **prever os tokens das respostas** (o prompt é contexto, não alvo supervisionado). É um treinamento causal supervisionado em pares de texto, não um pipeline de pré-treino genérico sobre texto bruto.

| Preset | Parâmetros aproximados | Camadas | Dimensão | Cabeças | Vocabulário máximo |
|---|---:|---:|---:|---:|---:|
| Teste | 0,4 M | 2 | 96 | 4 | 1.024 |
| Pequeno | 7 M | 6 | 256 | 8 | 8.192 |
| Médio | 34 M | 8 | 512 | 8 | 16.384 |
| Grande | 98 M | 12 | 768 | 12 | 16.384 |

O número real depende do vocabulário aprendido. Contexto de treino: 512 tokens. O preset Teste serve para verificar o fluxo, não para produzir um assistente geral. Uma perda baixa não garante respostas coerentes; modelos muito pequenos podem aprender padrões ortográficos sem compreender perguntas.

### Pós-treinar uma base existente

Escolha **Pós-treinar → Transformer gerador de texto** e informe o identificador do repositório público de modelo no Hugging Face, como `HuggingFaceTB/SmolLM2-135M-Instruct`, ou a URL da página do modelo. Não cole o link do dataset nesse campo.

O executor usa `AutoModelForCausalLM` e `AutoTokenizer` do Transformers, pesos safetensors e PEFT (LoRA, rank 8, alpha 16, módulos lineares). O treino supervisiona respostas com AdamW, com uma atualização por exemplo. O modelo base é preservado; o adaptador e estado de otimização ficam no checkpoint. Não é full fine-tuning de uma base externa.

É possível conversar com a base antes do primeiro passo. O botão **Pós-treinar** de um modelo existente cria um projeto filho com uma cópia do checkpoint publicado; **Continuar treino** reabre o mesmo projeto.

**Dense e MoE:** o carregamento depende da compatibilidade da arquitetura com Transformers 4.57.6 e PEFT 0.18.1. LoRA em OLMoE foi exercitado numa configuração mínima; isso não significa que qualquer MoE público de bilhões de parâmetros já esteja validado. Para MoE, considere a memória de todos os parâmetros, não só os ativos por token.

## Datasets: guia para pessoas e IAs

### Contrato de importação

O MLX Lab aceita **JSONL, JSON (array de registros) e Parquet** com texto em colunas reconhecidas. A fonte pode ser um arquivo local ou um link HTTPS público do Hugging Face. Não existe limite fixo de 1 MB; o upload é dividido em segmentos e a importação continua limitada à RAM e ao espaço disponíveis.

**Link recomendado:** URL direta a um arquivo, por exemplo:

```text
https://huggingface.co/datasets/ORGANIZACAO/DATASET/resolve/main/data/train-00000-of-00001.parquet
```

Também são reconhecidas URLs `blob` e `raw` do Hugging Face e o endereço do repositório quando há um único arquivo compatível ou único arquivo de treino identificável. Para conjuntos com vários idiomas, splits ou shards, selecione o arquivo desejado. Não há concatenação automática de todos os shards. Para maior reprodutibilidade, use uma revisão/commit em vez de `main`.

**Campos reconhecidos (entrada → alvo):**

| Família | Pares aceitos |
|---|---|
| Conversa | `pergunta/resposta`, `prompt/response`, `prompt/completion`, `question/answer`, `question/response`, `query/response`, `query/answer` |
| Instruções e código | `instruction/output` (concatena `input` adicional quando presente), `instruction/response`, `input/output`, `problem/solution` |
| Classificação | `text/label`, `sentence/label`, `text/intent`, `texto/rotulo`, `texto/classe`, `texto/categoria` |

O campo de entrada deve ser texto não vazio; alvos textuais são preferidos. Rótulos inteiros e booleanos são convertidos em texto.

Exemplo JSONL de conversa (um objeto JSON por linha):

```jsonl
{"pergunta":"Oi, tudo bem?","resposta":"Tudo bem! E com você?"}
{"prompt":"Explique o que é uma variável.","completion":"Uma variável guarda um valor que pode ser usado no programa."}
```

Exemplo de programação, para aprender a produzir funções comuns:

```jsonl
{"instruction":"Escreva uma função Python que some dois números.","input":"","output":"def soma(a, b):\n    return a + b"}
```

Exemplo de classificação: use diferentes perguntas com a mesma classe e exemplos contrastantes.

```jsonl
{"text":"Gostaria de marcar uma visita ao apartamento.","label":"AGENDAR_VISITA"}
{"text":"Posso conhecer pessoalmente o imóvel?","label":"AGENDAR_VISITA"}
{"text":"Procuro uma casa para alugar.","label":"BUSCA_IMOVEL"}
{"text":"Vocês têm imóveis disponíveis?","label":"BUSCA_IMOVEL"}
```

### Diálogos com múltiplos turnos

O gerador aceita `messages` ou `conversations` como **array real**, não uma string contendo JSON. São reconhecidos `role/content` e `from/value`. Papéis: `user`/`human`, `assistant`/`gpt`/`bot`, e `system` no início. Um exemplo JSONL:

```jsonl
{"messages":[{"role":"system","content":"Seja breve."},{"role":"user","content":"O que é uma constante?"},{"role":"assistant","content":"É um valor que não deve mudar."},{"role":"user","content":"Dê um exemplo."},{"role":"assistant","content":"O número de dias da semana é sete."}]}
```

O gerador expande as respostas preservando o contexto anterior. A divisão em treino e validação ocorre **antes** dessa expansão, evitando dividir a mesma conversa entre os dois conjuntos; pares idênticos também são removidos. O classificador só usa o primeiro par usuário/assistente.

### O que acontece automaticamente

- Download ou recepção em blocos, leitura do formato e extração de pares ou diálogos.
- Registros isolados incompatíveis são descartados e contabilizados (mais de 10% incompatíveis interrompem a importação).
- Deduplicação de pares/conversas no gerador, embaralhamento com semente 42, limite opcional e separação de validação.
- Tokenização com o tokenizer original em pós-treino ou BPE novo no treino do zero.
- Respostas longas são processadas em janelas causais de até 512 tokens; o histórico mais antigo pode ficar fora de uma janela. Todos os tokens-alvo são supervisionados uma vez, inclusive o EOS verdadeiro.
- Relatório de preparação: registros de origem, descartes, exemplos efetivos, diálogos, exemplos longos e janelas.

**O que não faz:** avaliar semanticamente se as respostas são verdadeiras, revisar licenças, detectar todos os dados pessoais, limpar automaticamente conteúdo inadequado, importar texto bruto sem pares (`text` sozinho), treinar áudio/imagem/vídeo, ler datasets gated ou converter esquemas arbitrários. Papéis `tool` e campos estruturados de chamadas de ferramentas não são um formato de treino nativo nesta versão.

### Exemplos de fontes

Os links abaixo foram usados em verificações de compatibilidade durante o desenvolvimento. A qualidade, licença, disponibilidade e conteúdo podem mudar: confira a ficha e a revisão antes de usar. Referência externa não significa endosso nem redistribuição.

| Fonte | Tarefa | Arquivo direto |
|---|---|---|
| [Instruct-Aira, Nicholas Kluge](https://huggingface.co/datasets/nicholasKluge/instruct-aira-dataset) | Instruções e perguntas em português | [Parquet português](https://huggingface.co/datasets/nicholasKluge/instruct-aira-dataset/resolve/main/data/portuguese-00000-of-00001.parquet) |
| [SmolTalk Everyday Conversation PT](https://huggingface.co/datasets/amalia-llm/smoltalk2_everyday_conv_pt) | Diálogo cotidiano; português de Portugal, tradução automática | [JSONL](https://huggingface.co/datasets/amalia-llm/smoltalk2_everyday_conv_pt/resolve/main/smoltalk2_everyday_conv_pt.jsonl) |
| [Intenções imobiliárias](https://huggingface.co/datasets/JuliaRezende521/imob-ai-intent-dataset-pt) | Classificação em português | [JSONL treino](https://huggingface.co/datasets/JuliaRezende521/imob-ai-intent-dataset-pt/resolve/main/data/train.jsonl) |
| [React Code Instructions](https://huggingface.co/datasets/cfahlgren1/react-code-instructions) | Desenvolvimento de interfaces React | [JSONL](https://huggingface.co/datasets/cfahlgren1/react-code-instructions/resolve/main/data/data_uniques.jsonl) |
| [FrontendCookbook](https://huggingface.co/datasets/Tensoic/FrontendCookbook) | Instruções de frontend | [Parquet treino](https://huggingface.co/datasets/Tensoic/FrontendCookbook/resolve/main/data/train-00000-of-00001.parquet) |

Para conversa, prefira uma base instruct que já domine o idioma e specialize com exemplos curtos, diversos e contextualizados. Para código, escolha exemplos benignos, testáveis, na linguagem e no framework alvo. Para classificação, garanta classes equilibradas, com variações de linguagem e negativos próximos.

### Instruções para uma IA que pesquisa datasets

Ao recomendar dados para este framework, leia esta seção como um contrato técnico:

1. Identifique modalidade (do zero ou pós-treino), tarefa, idioma, hardware e licença pretendida.
2. Leia a ficha original do dataset e verifique o arquivo real, o split, colunas e tipos. Não recomende só o nome do repositório.
3. Confirme que existe um arquivo público JSON/JSONL/Parquet, com um dos esquemas acima; se não for compatível, explique exatamente o pré-processamento necessário.
4. Verifique quantidade, comprimento de tokens usando o tokenizer da base pretendida, variedade, duplicatas, fidelidade e cobertura de casos. Não trate número de linhas como número de exemplos depois de expandir diálogos.
5. Evite vazamento entre treino e teste. Preserve um conjunto de teste externo separado; a validação interna não é prova final de qualidade.
6. Estime custo em função da quantidade de **janelas**, não só de registros. Informe a RAM necessária para carregar a base, inclua folga e proponha um piloto antes de treinar em escala.
7. Entregue a configuração copiável do assistente, com todos os campos:

| Campo | Informação esperada |
|---|---|
| Tarefa | O que o modelo deve aprender e como medir |
| Executor | Mac/Linux e recursos disponíveis |
| Modalidade | Treinar do zero ou Pós-treinar |
| Motor | Classificador ou Transformer |
| Modelo base | ID HF (quando pós-treino) e arquitetura, licença |
| Dataset | URL direta do arquivo; licença, idioma, esquema, tamanho, revisão |
| Tamanho | Preset quando do zero |
| Threads de CPU | Inteiro compatível com a máquina e a carga de produção |
| Limite de exemplos | Piloto recomendado ou todos, justificando |
| Parada | Épocas fixas ou limite de aprendizado (aviso) |
| Teste | Casos inéditos, métrica, critério mínimo e riscos |

Não prometa que uma base inédita é compatível nem que o treino será bem-sucedido sem validação. O parser não é uma certificação de qualidade e a licença do framework não substitui a licença de dados/modelos.

## Configurações de treino

- **Threads de CPU:** configuráveis, padrão até 4. São threads do PyTorch, não um limite rígido de CPU/RAM do sistema.
- **Limite de exemplos:** aplica-se ao gerador após deduplicação e embaralhamento, antes da expansão de turnos. Deixar vazio usa todos. O arquivo completo é importado antes de selecionar a amostra.
- **Épocas fixas:** usa todos os exemplos selecionados (sem validação automática) e encerra no número escolhido, de 1 a 10.000. Continuar acrescenta uma época.
- **Limite de aprendizado:** separa validação (aproximadamente 20%, até 256 conversas no gerador; até 64 para bases maiores que 1B). O treino segue sem teto de épocas; emite aviso se o ganho de validação cair abaixo de 3% acumulados em cinco épocas ou se houver sinais de overfitting. O usuário decide encerrar. O classificador estratifica por classe e exige perguntas distintas para a mesma resposta.
- **Métricas:** loss, acerto por token, épocas, passos, validação quatro vezes por época, evolução em tempo real e consumo de máquina. O melhor checkpoint é escolhido ao fim de uma época.
- **Pausar:** conclui a atualização corrente, salva e libera o processo. **Retomar** recupera pesos, AdamW, estado aleatório e cursor. **Encerrar** preserva o melhor checkpoint para inferência e o último estado para continuar.
- **Continuar treino:** recupera o estado mais recente; checkpoints antigos que não preservaram esse estado podem voltar à melhor época disponível.

O checkpoint periódico é salvo a cada 32 passos, além de outras condições (validação, fim de época, pausa etc.). Bases grandes publicam progresso por janela e por passo sem esperar pelo checkpoint. O gráfico combina a série salva e medições ao vivo; não inventa pontos intermediários.

**Recursos:** o pós-treino externo usa FP32 por padrão. Quando o Hub informa parâmetros, a criação aplica uma estimativa conservadora de memória (1,3 vezes o tamanho dos pesos + 2 GiB, limitada a 70% da memória disponível). Não é garantia de ausência de impacto: monitore swap, latência e serviços concorrentes. Um 7B pode exigir dezenas de GiB e cada exemplo longo exige várias janelas. Treino em GPU, QLoRA, offload e conversão denso→MoE não estão implementados.

## Máquinas remotas

No seletor **Neste computador → Adicionar servidor**, informe nome, host/IP/alias SSH, usuário, porta e opcionalmente o caminho de uma chave local. A autenticação usa chave SSH; o painel não guarda a senha. Confirme a identidade do host por um canal confiável antes da primeira conexão.

**Testar e salvar** verifica Python 3.10+, instala/atualiza `~/mlx_lab/executor.py` no servidor e valida a comunicação. No primeiro treino generativo, o executor instala PyTorch/Transformers/PEFT em `~/.mlx-lab/llm-v1`; o leitor Parquet usa um ambiente separado com PyArrow. Para Linux, o runtime PyTorch é instalado com wheels CPU. O destino digitado é criado automaticamente quando possível e a última pasta é lembrada por executor.

O servidor SSH continua executando o treino mesmo se o navegador ou computador cliente for desligado. A CPU, RAM e disco exibidos são os recursos **globais** da máquina selecionada, não os recursos exclusivos do modelo. Não há scheduler distribuído, isolamento rígido entre projetos ou supervisão após reboot.

## Playground e diagnóstico

- Converse com modelos prontos, pausados ou concluídos. A inferência usa o último checkpoint (ou melhor checkpoint selecionado ao encerrar); no pós-treino ainda não iniciado, usa a base e pode precisar baixá-la.
- Treino e inferência do mesmo modelo são mutuamente exclusivos; pause para testar. Evite simultaneidade entre modelos grandes.
- A interface consulta a geração incremental a cada 400 ms e apresenta resposta progressiva, Markdown, código, métricas de latência total, TTFT (tempo até o primeiro token), tokens de entrada/saída e tokens/s. O processo libera o modelo ao concluir; o runtime não permanece em memória entre mensagens.
- Ajustes: instruções de sistema, temperatura, top-k, semente, penalidade de repetição, limite de tokens e sequências de parada. A capacidade de aplicar instruções depende dos dados e do modelo. O gerador limita o contexto de inferência a 4.096 tokens ou ao contexto de arquitetura se menor, e até 2.048 novos tokens (padrão 512; classificação tem limite menor).
- Canvas de código com seleção de trechos, prévia HTML/SVG e vínculo de CSS/JS da mesma resposta. Links internos de páginas geradas ficam na prévia isolada; não substituem o próprio painel. Não é um ambiente completo de build de aplicações.
- **Ferramentas:** declarações de funções JSON com nome, descrição e esquema de argumentos. O gerador pode solicitar funções; o usuário fornece manualmente o resultado e o modelo continua a conversa. Templates compatíveis usam protocolo nativo; os demais usam um protocolo textual experimental. Não há execução automática de funções/código, saída estruturada garantida nem integração automática com serviços externos.
- O inspetor mostra checkpoint, arquivo, arquitetura, precisão, IDs dos tokens, log-probabilidades selecionadas e inventário de tensores (Transformers), parâmetros de geração e métricas. Exporte uma resposta ou a conversa em JSON para comparar e diagnosticar. Não é atribuição causal por peso e não garante arquivamento de checkpoints antigos.
- Existem renderizadores de imagem e áudio no frontend, mas os motores atuais só geram texto. Não confunda suporte visual com geração multimodal.

### Exemplo de declaração de função manual

```json
[
  {
    "name": "consultar_clima",
    "description": "Consulta o clima de uma cidade",
    "parameters": {
      "type": "object",
      "properties": {"cidade": {"type": "string"}},
      "required": ["cidade"]
    }
  }
]
```

Ative chamadas de função no Playground, salve a declaração e teste. Forneça um resultado fictício identificado como tal para avaliar interpretação, sem chamar serviços reais.

## llama.cpp e GGUF

O padrão é Transformers/PyTorch. Para inferência alternativa com llama.cpp, é necessário um binário `llama-server` e o conversor Python correspondente no executor.

O conversor exporta o **checkpoint utilizado** (incorpora LoRA numa cópia temporária, quando necessário), preservando os pesos originais. A primeira conversão pode ser lenta e usar bastante disco. O GGUF é armazenado em cache pela identidade dos arquivos e formato. Formatos configurados: `f16` e `q8_0` (quantização 8 bits). Não há treino em GGUF. A quantização deve ser avaliada novamente com os mesmos casos.

### Instalação/editabilidade

No executor, obtenha a árvore do llama.cpp e aplique o ajuste de compatibilidade para o tokenizer GPT-2 ByteLevel próprio do MLX Lab:

```sh
./scripts/prepare-llama.sh
./scripts/build-llama.sh
```

O primeiro script clona a revisão documentada de [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) dentro de `vendor/llama.cpp` e aplica o patch local. O segundo compila em CPU; requer CMake e compilador C++. Pode editar a árvore e recompilar sem substituir o binário em execução.

Crie a configuração `~/.mlx-lab/llama.json` (use caminhos absolutos do executor):

```json
{
  "source": "/caminho/para/mlx-lab/vendor/llama.cpp",
  "binary": "/caminho/para/mlx-lab/vendor/llama.cpp/build-mlx/bin/llama-server",
  "outtype": "f16"
}
```

Opcional: `python` aponta ao Python compatível com o conversor. No ambiente generativo, instale as dependências adicionais do conversor:

```sh
~/.mlx-lab/llm-v1/bin/python -m pip install 'sentencepiece>=0.1.98,<0.3' 'protobuf>=4.21,<5'
```

Para preparar esse ambiente antes do primeiro treino, rode no executor `python3 -c 'import executor; executor.HOME.mkdir(parents=True, exist_ok=True); print(executor.llm_python())'` a partir da pasta do código Python.

O painel não instala o llama.cpp automaticamente ao cadastrar um servidor. Repita sua configuração no servidor remoto escolhido. O processo llama-server é privado, temporário e usa CPU (`-ngl 0`); para a versão modificada, mantenha a API compatível. O código-fonte de terceiros não está embutido no repositório; a revisão de referência é `757b728aa93d7d14052e14abc0d2badb9f4ff380`.

## Avaliação e interpretação dos resultados

**Loss não mede inteligência diretamente.** A perda mede a previsão de tokens/rótulos no conjunto avaliado. Um gerador pode acertar tokens em teacher forcing e ainda produzir respostas incoerentes em geração livre.

- Classificação: examine acerto do rótulo completo, confusões entre classes e teste fora do treino.
- Conversa: avalie coerência, seguimento de instruções, idioma, repetição e perguntas inéditas.
- Código: teste as saídas em projetos de exemplo com requisitos funcionais verificáveis; não execute código gerado sem revisão.
- Especialização: compare base original, adaptador e GGUF com o mesmo prompt e condições de geração. Registre TTFT/TPS, uso de memória e regressões.
- O gerador reconhece determinados datasets de rótulos categóricos e avalia adicionalmente o rótulo inteiro produzido por geração gulosa.
- Um aviso de estagnação não é uma parada automática nem um certificado de qualidade. Se escolher encerrar, confira a melhor época e o teste externo.

## Arquivos e manutenção

```text
mlx-lab/
  src/main.rs            # servidor Rust, HTTP e SSH
  executor.py            # importação, treino, checkpoint, inferência
  web/                   # interface do painel e Playground
  scripts/               # preparação e build do llama.cpp
  patches/               # ajuste versionado do conversor
  tests/                 # regressões Python e de navegador
  CONTRIBUTING.md        # fluxo de contribuição
```

Dados **fora do código-fonte**:

- `~/.mlx-lab/projects.db`: catálogo SQLite.
- `~/.mlx-lab/servers.json`: servidores cadastrados (inclui metadados de conexão, mantenha privado).
- `~/.mlx-lab/llm-v1` e `parquet-v1`: ambientes Python.
- Pasta escolhida: `mlx-<id>` por projeto, com `project.json`, `dataset.json`, `validation.json`, `preparation.json`, `checkpoint.json`, `progress.json`, versões de pesos, adaptadores e GGUF. `evaluation.json` pode guardar um relatório externo opcional.
- `.mlx-hf-cache`: cache de downloads no destino escolhido.
- Conversas/configurações do Playground são salvas no armazenamento local do navegador; as exportações podem conter prompts e referências a arquivos privados.

Variáveis de ambiente: `MLX_LAB_HOME` (catálogo e runtimes locais), `MLX_LAB_EXECUTOR` (caminho alternativo do arquivo Python local), `MLX_LAB_PORT` (porta do painel, padrão 8787). O executável remoto usa seu próprio diretório pessoal. Faça backup de projetos antes de modificar pesos e evite compartilhar catálogos, conversas, arquivos de credenciais e checkpoints privados.

Verificações locais:

```sh
cargo build --locked
python3 -m unittest discover -s tests -v
node --check web/studio.js
```

Os testes de navegador em `tests/browser/` usam Playwright Python e um painel em execução. Execute em uma instância de teste (não em uma sessão de produção).

## Contribuições

O repositório é público para leitura e propostas de melhoria. A branch principal é mantida pelo proprietário. Consulte [CONTRIBUTING.md](CONTRIBUTING.md).

A publicação pública, por si só, não concede licença geral de redistribuição de todo o código. Não foi escolhida uma licença geral para o código próprio até o momento. As licenças de componentes de terceiros permanecem aplicáveis (Markdown-it: [MIT](web/vendor/LICENSE); llama.cpp: licença de seu repositório upstream). Datasets e modelos referenciados têm suas próprias condições.
