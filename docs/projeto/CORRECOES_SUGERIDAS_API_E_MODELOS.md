# Relatório para outra IA: API, modelos de dados e comportamentos (sem fluxos de inferência)

Este documento resume o que foi **verificado em runtime** no projeto TGR-01 (`src/server/llm_server.py`, `src/utils/config.py`, `src/tgr01/model_registry.py`, `src/tgr01/live_execute.py`, `src/trading/broker.py`, `src/tgr01/decision_parser.py`). **Não foram exercitados** `POST /step`, merge de modelos, `test32b` ou qualquer orquestração LLM.

**Ambiente da verificação:** Windows, venv em `d:\A-PROJETOS!\IA\.venv`, execução com `TestClient` (Starlette/FastAPI) após instalar `httpx` (não constava no `requirements/requirements.txt` / `requirements/requirements.runtime.txt`).

---

## 1. Endpoints HTTP (FastAPI)

| Rota | Resultado observado | Observação |
|------|---------------------|------------|
| `GET /health` | `200`, `{"status":"ok"}` | OK |
| `GET /models` | `200`, lista de basenames `.gguf` | Pode retornar **0 modelos** se pastas sob `BASE_MODELS_DIR` / `MODELS_DIRS` estiverem vazias ou com caminho divergente do disco real |
| `GET /mb-config` | `200`, flags booleanas | Reflete `.env` sem vazar segredos |
| `GET /gpu-check` | `200`, GPU offload conforme ambiente | Import `llama_cpp` no handler |
| `POST /execute` com `ENABLE_LIVE_TRADING=false` | **403** para qualquer corpo JSON “plausível” | O endpoint **bloqueava antes** de validar ticker/side/qty; requisições com ticker inválido (`XRP`), `side` inválido (`hold`) ou `sell` sem `qty` retornavam a **mesma** mensagem `ENABLE_LIVE_TRADING=false no .env` |
| `POST /execute` com corpo sem campo obrigatório `side` | **422** (Pydantic) | Validação de schema OK |

**Sugestão de correção (API):** decidir contrato explícito: ou documentar que **403 tem precedência** sobre erros de negócio, ou **validar o corpo** (ticker/side/qty/value_brl) antes do gate de `ENABLE_LIVE_TRADING`, retornando `400`/`422` coerentes quando o trading estiver desligado.

---

## 2. Modelos Pydantic (`StepRequest`, `ExecuteRequest`)

- **`StepRequest`:** `history_hours` e `forecast_hours` **aceitavam valores negativos** (ex.: `history_hours=-1` validava sem erro). Não havia `Field(ge=0)` nem validadores.
- **`ExecuteRequest`:** `buy` com `value_brl=None` e `qty=None` **passava na validação Pydantic**; a falha só aparecia depois, na lógica de execução/broker.

**Sugestão:** restringir ranges nos `Field(...)` e, para `buy`, exigir `value_brl` ou regra explícita documentada na OpenAPI.

---

## 3. `execute_market_order` (`src/tgr01/live_execute.py`)

Com `ENABLE_LIVE_TRADING=false`, **todas** as chamadas retornavam a mesma mensagem genérica (`ENABLE_LIVE_TRADING não está ativo no .env`), **sem distinguir** ticker ou `side` inválidos. Isso espelhava o gate no início da função.

**Typo na mensagem de erro (linha ~51):** o texto dizia `LIVE_MAX_ORDERS_POR_HORA` mas a variável de ambiente/config é `LIVE_MAX_ORDERS_PER_HOUR` — alinhar nome na mensagem para evitar confusão ao depurar.

---

## 4. `model_registry` (`src/tgr01/model_registry.py`)

Com `.env` apontando para pastas sem GGUF ou paths incorretos, `list_gguf_basenames()` pode retornar **lista vazia** e `resolve_math_model_path`, `resolve_cio_model_path` e `resolve_fallback_stable_path` podem retornar **string vazia**.

**Sugestão:** garantir que `BASE_MODELS_DIR` no `.env` aponte para a pasta real onde os GGUF estão, ou documentar que `/models` e a tríade local dependem disso.

---

## 5. `DemoBroker` (`src/trading/broker.py`)

Smoke manual com preço fixo: `buy` com `value_brl` e `sell` com `qty` retornaram `status: filled` e atualizaram `capital`/`assets` como esperado. **Sem problema observado** nesse fluxo.

---

## 6. `parse_cio_decision` / `ParsedCioDecision` (`src/tgr01/decision_parser.py`)

- Texto com `DECISAO_FINAL: COMPRAR 25%` → `COMPRAR`, `25` (OK).
- Texto sem padrão reconhecido → `AGUARDAR`, `0` (comportamento documentado no docstring).

**Testes automatizados:** o venv do projeto pode **não ter `pytest` instalado**; para rodar `src/tests/test_decision_parser.py`, instalar dependência de dev.

---

## 7. Dependências e ferramentas

- **`httpx`:** necessário para `fastapi.testclient.TestClient` / Starlette; **não listado** em `requirements/requirements.txt` nem `requirements/requirements.runtime.txt`. Vale adicionar como dependência de desenvolvimento ou documentar.
- **`pytest`:** ausente em alguns venvs; para CI/local, incluir em `requirements/requirements-dev.txt` ou equivalente.

---

## 8. Itens **não** cobertos neste relatório

- `POST /step` e `run_triade_sequential` (inferência / LM Studio / GGUF).
- Chamadas reais ao Mercado Bitcoin (`MBBroker.place_market_order`, OAuth) com trading ligado.
- GUI Electron / `gui/main.js` e bridge JSON-RPC além do que está espelhado no servidor HTTP.

---

## Resumo executivo (o que outra IA deve priorizar)

1. **Contrato de `POST /execute`:** 403 global vs validação de entrada; mensagens distintas para corpo inválido.
2. **Validação Pydantic:** limites não negativos em `StepRequest`; regras para `ExecuteRequest` em `buy`/`sell`.
3. **Mensagem `LIVE_MAX_ORDERS_POR_HORA` → alinhar com `LIVE_MAX_ORDERS_PER_HOUR`.**
4. **Caminhos de modelos:** `.env` / `BASE_MODELS_DIR` vs disco real (lista vazia em `/models`).
5. **Opcional:** `httpx` + `pytest` nas dependências de desenvolvimento.
