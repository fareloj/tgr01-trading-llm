# TGR-01 — Trading com LLM

> Agente de análise e execução de ordens integrado a modelos de linguagem (LLMs), dados de mercado em tempo real e a exchange **Mercado Bitcoin**.

---

## Visão Geral

O **TGR-01** é um sistema de trading inteligente que combina análise técnica, análise de notícias e tomada de decisão por LLMs em uma arquitetura de três agentes sequenciais — chamada de **Tríade**:

```
Dados de Mercado + Notícias
         │
         ▼
  ┌──────────────┐     ┌──────────────┐     ┌──────────────────────┐
  │ Math Analyst │────▶│ News Analyst │────▶│  CIO (Decisão Final) │
  │ RSI/MACD/SMA │     │  Sentimento  │     │  Compra / Venda / Hold│
  └──────────────┘     └──────────────┘     └──────────────────────┘
                                                       │
                                                       ▼
                                             Execução via MB OAuth
```

O servidor expõe uma **API REST (FastAPI)** que pode ser consumida pela interface **Electron** ou por qualquer cliente HTTP.

---

## Funcionalidades

- **Análise técnica automática** — RSI, MACD, SMA-20/50 via `ta`/`scipy`
- **Análise de notícias** — scraping e classificação de sentimento
- **Decisão LLM em múltiplas fases** — Math Agent → News Agent → CIO (decisão executiva)
- **Dois backends de LLM** — LM Studio (API OpenAI local) ou GGUF local via `llama-cpp-python`
- **Execução live controlada** — integração com Mercado Bitcoin via OAuth2
- **Controles de risco configuráveis** — limites de valor, cooldown e máximo de ordens/hora
- **Interface desktop** — app Electron com gráficos (Chart.js) e bridge Python
- **Fine-tuning** — scripts para DeepSeek R1, Qwen e FinGPT com Unsloth
- **RAG** — base de conhecimento com FAISS para contexto de mercado
- **Backtesting** — simulação sobre dados históricos (PETR4, VALE3, BTC, etc.)

---

## Estrutura do Projeto

```
tgr01-trading-llm/
│
├── src/                        # Núcleo Python
│   ├── server/
│   │   └── llm_server.py       # Servidor FastAPI (ponto de entrada principal)
│   ├── tgr01/
│   │   ├── orchestrator.py     # Tríade sequencial (Math → News → CIO)
│   │   ├── decision_parser.py  # Interpretação da decisão do LLM
│   │   ├── live_execute.py     # Execução de ordens no Mercado Bitcoin
│   │   └── model_registry.py  # Descoberta de modelos GGUF e fallback
│   ├── trading/
│   │   ├── trading_agent.py    # Lógica principal de trading
│   │   ├── math_analyst.py     # Indicadores técnicos
│   │   ├── news_analyst.py     # Scraping e sentimento de notícias
│   │   ├── execution_agent.py  # Agente CIO (decisão final)
│   │   ├── technical_analysis.py
│   │   ├── broker.py           # Wrapper da API Mercado Bitcoin
│   │   └── prompt_grounding.py # Templates de prompt para os agentes
│   ├── training/               # Scripts de fine-tuning (DeepSeek, Qwen, FinGPT)
│   ├── utils/
│   │   ├── config.py           # Configurações via Pydantic + .env
│   │   ├── llm_loader.py       # Carregamento de GGUF via llama-cpp-python
│   │   ├── lm_studio_loader.py # Cliente HTTP para LM Studio
│   │   ├── trading_simulation.py # Motor de backtesting
│   │   └── news_scraper.py     # Web scraping de notícias financeiras
│   ├── integrations/
│   │   └── mb_oauth.py         # Cliente OAuth2 do Mercado Bitcoin
│   ├── rag/
│   │   └── rag_engine.py       # Motor RAG com FAISS
│   ├── tools/
│   │   └── smoke_mb.py         # Teste rápido de credenciais MB
│   └── tests/
│       ├── test_decision_parser.py
│       └── test_trader_level.py
│
├── gui/                        # Interface desktop (Electron)
│   ├── main.js                 # Janela Electron
│   ├── index.html              # UI principal com Chart.js
│   ├── bridge.py               # Comunicação Python ↔ Electron
│   └── package.json
│
├── data/                       # Dados históricos e datasets de treino
│   ├── *.csv                   # ABEV3, BBDC4, BTC, ITUB4, PETR4, VALE3 (2020–2026)
│   ├── *.jsonl                 # Datasets de fine-tuning e RAG
│   └── knowledge_base/         # Documentos para RAG
│
├── requirements/
│   ├── requirements.txt        # Dependências completas (ML, RAG, API)
│   ├── requirements.runtime.txt # Mínimo para rodar o servidor
│   └── requirements-dev.txt    # Ferramentas de desenvolvimento (pytest, httpx)
│
├── scripts/                    # Atalhos Windows (.bat) e PowerShell
├── docs/                       # Documentação interna e referência da API MB
├── .env.example                # Modelo de variáveis de ambiente (sem segredos)
├── CONTRIBUTING.md             # Guia de contribuição
└── LICENSE                     # Licença proprietária
```

---

## Pré-requisitos

| Requisito | Versão mínima | Observação |
|-----------|--------------|------------|
| Python | 3.10+ | Verificar com `python --version` |
| LM Studio | qualquer | Opcional; necessário se `LM_STUDIO_ENABLED=true` |
| CUDA (GPU) | 11.8+ | Opcional; acelera modelos GGUF |
| Node.js | 18+ | Apenas para a interface Electron (`gui/`) |

> **Sem GPU:** reduza `N_GPU_LAYERS=0` no `.env` para rodar apenas em CPU (mais lento).

---

## Instalação

### 1. Clone o repositório

```bash
git clone https://github.com/fareloj/tgr01-trading-llm.git
cd tgr01-trading-llm
```

### 2. Crie e ative um ambiente virtual

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (cmd)
.venv\Scripts\activate.bat

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

### 3. Instale as dependências

**Instalação completa** (treino, RAG, fine-tuning incluídos):
```bash
pip install -r requirements/requirements.txt
```

**Instalação mínima** (apenas servidor + execução + MB):
```bash
pip install -r requirements/requirements.runtime.txt
```

**Extras para desenvolvimento** (testes, linting):
```bash
pip install -r requirements/requirements-dev.txt
```

### 4. Configure o ambiente

```bash
cp .env.example .env
```

Edite o arquivo `.env` com suas configurações. Veja a seção [Configuração](#configuração) abaixo.

### 5. Suba o servidor

```bash
uvicorn src.server.llm_server:app --reload --host 127.0.0.1 --port 8000
```

Acesse a documentação interativa em: `http://127.0.0.1:8000/docs`

---

## Configuração

O arquivo `.env` controla todo o comportamento do sistema. Abaixo estão os principais grupos:

### Mercado Bitcoin (OAuth)

```env
MB_CLIENT_ID=         # ID do cliente OAuth
MB_CLIENT_SECRET=     # Segredo OAuth (NUNCA commite este valor)
MB_API_PIN=           # PIN da API MB
MB_SCOPE=global
```

> Crie suas credenciais em: [https://www.mercadobitcoin.com.br/plataforma/api](https://www.mercadobitcoin.com.br/plataforma/api)

### Backend de LLM

**Opção A — LM Studio (recomendado):**
```env
LM_STUDIO_ENABLED=true
LM_STUDIO_BASE_URL=http://127.0.0.1:1234/v1
LM_STUDIO_API_KEY=lm-studio
LM_STUDIO_MODEL_MATH=nome-do-modelo-para-analise   # Ex.: deepseek-r1-distill-qwen-7b
LM_STUDIO_MODEL_CIO=nome-do-modelo-para-decisao    # Ex.: qwen2.5-14b-instruct
```

**Opção B — GGUF local via llama-cpp:**
```env
LM_STUDIO_ENABLED=false
MATH_MODEL_PATH=/caminho/absoluto/math-model.gguf
CIO_MODEL_PATH=/caminho/absoluto/cio-model.gguf
BASE_MODELS_DIR=/pasta/com/modelos/gguf
N_GPU_LAYERS=28    # Camadas na GPU (0 = só CPU)
N_CTX=4096         # Tamanho do contexto
```

### Controles de Risco (Trading Live)

```env
ENABLE_LIVE_TRADING=false          # false = modo simulação (recomendado para testes)
LIVE_MIN_ORDER_BRL=1.0             # Valor mínimo por ordem (R$)
LIVE_MAX_ORDER_BRL=5.0             # Valor máximo por ordem (R$)
LIVE_ORDER_COOLDOWN_SEC=90         # Intervalo mínimo entre ordens (segundos)
LIVE_MAX_ORDERS_PER_HOUR=30        # Máximo de ordens por hora
```

> **Importante:** Sempre teste com `ENABLE_LIVE_TRADING=false` antes de ativar ordens reais.

---

## API REST

O servidor expõe os seguintes endpoints:

| Método | Endpoint | Descrição |
|--------|----------|-----------|
| `GET` | `/health` | Status do servidor |
| `GET` | `/models` | Lista modelos GGUF disponíveis |
| `GET` | `/mb-config` | Status das credenciais MB (sem expor segredos) |
| `POST` | `/step` | Executa uma análise completa (Tríade) |
| `POST` | `/execute` | Envia ordem de compra/venda ao Mercado Bitcoin |

### Exemplo: análise de ativo

```bash
curl -X POST http://127.0.0.1:8000/step \
  -H "Content-Type: application/json" \
  -d '{
    "ticker": "BTC",
    "model": "auto",
    "history_hours": 24,
    "forecast_hours": 4
  }'
```

### Exemplo: executar ordem

```bash
curl -X POST http://127.0.0.1:8000/execute \
  -H "Content-Type: application/json" \
  -d '{
    "ticker": "BTC",
    "side": "buy",
    "value_brl": 5.0
  }'
```

> O endpoint `/execute` só funciona com `ENABLE_LIVE_TRADING=true` e credenciais MB configuradas.

---

## Interface Desktop (Electron)

A interface gráfica é opcional e roda como app Electron com bridge Python.

```bash
cd gui
npm install
npm start
```

A janela inicia o servidor FastAPI automaticamente e exibe:
- Gráficos de preço em tempo real (Chart.js)
- Painel de análise da Tríade
- Controles de execução de ordens

---

## Desenvolvimento

### Executar testes

```bash
PYTHONPATH=. pytest src/tests/ -v
```

### Testar credenciais do Mercado Bitcoin

```bash
PYTHONPATH=. python -m src.tools.smoke_mb
```

### Rodar backtesting

```bash
PYTHONPATH=. python -m src.utils.run_simulation
```

### Fine-tuning de modelos

Os scripts de treino estão em `src/training/`. Exemplo com DeepSeek:

```bash
PYTHONPATH=. python src/training/finetune_deepseek.py
```

> Requer dependências completas (`requirements.txt`) e GPU com VRAM suficiente.

---

## Fluxo da Tríade Sequencial

```
┌─────────────────────────────────────────────────────────────────┐
│                         POST /step                              │
│                                                                 │
│  1. Coleta dados históricos de preço (yfinance / MB API)        │
│  2. Calcula indicadores: RSI, MACD, SMA-20, SMA-50              │
│  3. Busca notícias relevantes ao ativo                          │
│                                                                 │
│  ┌─────────────────┐                                            │
│  │  Math Analyst   │  Analisa setup técnico (LLM)               │
│  └────────┬────────┘                                            │
│           │ relatório técnico                                   │
│           ▼                                                     │
│  ┌─────────────────┐                                            │
│  │  News Analyst   │  Analisa sentimento de notícias (LLM)      │
│  └────────┬────────┘                                            │
│           │ relatório de sentimento                             │
│           ▼                                                     │
│  ┌─────────────────┐                                            │
│  │  CIO Decision   │  Combina relatórios → BUY / SELL / HOLD    │
│  └────────┬────────┘                                            │
│           │ decisão final + justificativa                       │
│           ▼                                                     │
│     Retorna JSON com análise completa                           │
└─────────────────────────────────────────────────────────────────┘
```

O orquestrador carrega e descarrega modelos de forma inteligente: se os modelos Math e CIO forem diferentes, o Math é descarregado antes de carregar o CIO (economizando VRAM).

---

## Segurança

- **Nunca commite** credenciais: `MB_CLIENT_SECRET`, `MB_API_PIN`, tokens, chaves de API ou o arquivo `.env`
- **Nunca commite** modelos `.gguf` (arquivos grandes, ignorados pelo `.gitignore`)
- **Checkpoints de treino** (`outputs/checkpoint-*`) ficam fora do Git (GitHub rejeita arquivos > 100 MB)
- Use caminhos genéricos em documentação (ex.: `/caminho/para/modelos`, não caminhos reais do seu sistema)
- Se credenciais forem expostas por engano: **revogue imediatamente** no painel do Mercado Bitcoin e use `git filter-repo` para limpar o histórico

---

## Dados Históricos Incluídos

O diretório `data/` contém CSVs com dados de 2020 a 2026:

| Ativo | Arquivo |
|-------|---------|
| Petrobras | `PETR4.csv` |
| Vale | `VALE3.csv` |
| Itaú | `ITUB4.csv` |
| Ambev | `ABEV3.csv` |
| Bradesco | `BBDC4.csv` |
| Bitcoin | `BTC.csv` |

Também estão incluídos datasets `.jsonl` para fine-tuning e RAG.

---

## Contribuição

Leia [CONTRIBUTING.md](CONTRIBUTING.md) antes de abrir um PR. Pontos principais:

- Armazene credenciais apenas em `.env` (nunca no código)
- Commits em português, imperativo, 50–72 caracteres
- Teste com `ENABLE_LIVE_TRADING=false` antes do push
- Rode o smoke test de OAuth: `PYTHONPATH=. python -m src.tools.smoke_mb`
- Mantenha commits pequenos e focados

---

## Licença

Licença **proprietária** (texto em português e inglês em [LICENSE](LICENSE)).

Consulta pública permitida. **Não** autoriza copiar, modificar ou redistribuir sem permissão escrita do titular.

Sugestões e melhorias: abra uma issue ou leia [CONTRIBUTING.md](CONTRIBUTING.md).
