# Implementação — correções (API, modelos, pipeline)

Documento de acompanhamento das mudanças aplicadas com base em:

- `CORRECOES_SUGERIDAS_API_E_MODELOS.md`
- `ANALISE-MELHORIAS.md`

Data de referência: 2026-04-01.

## Objetivo

Aplicar melhorias acordadas nos relatórios **sem alterar** o fluxo padrão da GUI (bridge + `USE_HTTP_SERVER=false`) e **sem** refatorações grandes em Electron ou autenticação em `/execute` (itens explicitamente de maior escopo / risco de regressão).

---

## Alterações realizadas

### 1. FastAPI — `src/server/llm_server.py`

- **`StepRequest`:** `history_hours` e `forecast_hours` com `Field(..., ge=0)` para rejeitar negativos (422).
- **`ExecuteRequest`:**
  - `ticker` restrito a `BTC`, `ETH`, `SOL` (422 se inválido).
  - `side` normalizado e restrito a `buy` / `sell` (422 se inválido).
  - `buy` exige `value_brl > 0`; `sell` exige `qty > 0` (422).
- **`POST /execute`:** O Pydantic valida o corpo **antes** do handler; requisições malformadas recebem **422** em vez de **403** genérico por `ENABLE_LIVE_TRADING`. O **403** permanece só quando o corpo é válido mas o trading está desligado.

### 2. Execução LIVE — `src/tgr01/live_execute.py`

- Mensagem de limite por hora corrigida: texto alinhado à variável **`LIVE_MAX_ORDERS_PER_HOUR`** (antes citava `LIVE_MAX_ORDERS_POR_HORA`).

### 3. OAuth / Mercado Bitcoin — `src/integrations/mb_oauth.py` + `src/trading/broker.py`

- **`MBOAuthClient`:** propriedade pública `access_token_expires_at` (timestamp já com margem de `expires_in`).
- **`MBBroker._auth_header`:** deixa de usar TTL fixo de 50 minutos; usa a expiração retornada pela API (com piso `now + 60s` para evitar relógio colado no limite).

### 4. Carregamento GGUF — `src/utils/llm_loader.py`

- Corrigida lógica morta: faixa **`> 13` GB** é avaliada **antes** de **`> 10` GB**, para que o aviso crítico e o cap de camadas para modelos muito grandes realmente se apliquem.

### 5. Math / dados — `src/trading/math_analyst.py`

- Diretório `data/` resolvido em relação à **raiz do projeto** (`Path(__file__).resolve().parents[2]`), reduzindo dependência do `cwd`.
- Se não houver linhas em `stats` após indicadores, **não** acessa `stats[-1]`; usa snapshot `dados_insuficientes_para_indicadores` e segue o prompt sem quebrar a Tríade.

### 6. Indicadores técnicos — `src/trading/technical_analysis.py`

- Retorno antecipado se o DataFrame ficar **vazio** após `dropna`.
- **Aviso** se houver **menos de 50 barras** (janelas longas podem ficar NaN).
- Bloco principal de cálculo envolvido em **`try/except`**: falha em `ta` não derruba o processo inteiro; devolve o DataFrame no estado alcançado.

### 7. Dependências de desenvolvimento — `requirements/requirements-dev.txt` (novo)

- Inclui `httpx` (TestClient / Starlette) e `pytest`, com `-r requirements/requirements.runtime.txt` como base sugerida para ambiente “app”.

---

## Itens dos .md originais **não** implementados aqui (deliberado)

| Item | Motivo |
|------|--------|
| `POST /step` com código HTTP 4xx/5xx em erro | `gui/main.js` (modo HTTP) faz `fetch` + `r.json()` sem tratar `!r.ok`; corpo `{error}` em **200** foi mantido para estabilidade. |
| API key / auth em `/execute` | Mudança de segurança ampla; exige desenho de produto + cliente HTTP. |
| Electron `contextIsolation` / DevTools | Frontend; escopo grande e risco de regressão na GUI. |
| Scraping de notícias robusto / RSS | Fora do conjunto mínimo desta rodada. |
| `init_env()` único | Refatoração transversal; risco em scripts e imports. |
| Unificar `requirements/requirements.txt` vs `requirements/requirements.runtime.txt` | Apenas documentado via `requirements/requirements-dev.txt`; unificação total pode afetar treino vs runtime. |
| `_mb_private_post` na bridge | Apenas placeholder; execução real já vai por `MBBroker` / `live_execute`. |

---

## Verificação sugerida

```text
.venv\Scripts\python -m compileall src gui\bridge.py
pip install -r requirements/requirements-dev.txt
.venv\Scripts\python -m pytest src\tests\test_decision_parser.py -q
```

---

## Próximos passos opcionais

1. Se `USE_HTTP_SERVER=true`, ajustar `main.js` para `if (!r.ok)` e mapear `detail` → log/UI.
2. Token opcional em header para `POST /execute` + documentação de bind em `127.0.0.1` apenas.
3. Garantir `BASE_MODELS_DIR` no `.env` apontando para a pasta real de GGUF (lista vazia em `GET /models`).
