# Contribuindo no TGR-01

## Segredos e Mercado Bitcoin (MB)

- Coloque credenciais apenas no arquivo **`.env` na raiz do projeto** (mesmo nível que `src/` e `gui/`). Nunca commite `.env`: já está no `.gitignore`.
- Copie variáveis a partir de [`.env.example`](.env.example). Nomes aceitos para client id/secret incluem aliases documentados lá.
- **Não** logue `MB_CLIENT_SECRET`, tokens completos ou PIN em `print`, `safe_print`, respostas JSON da UI ou logs públicos.

## Onde mexer (contrato de API)

| Responsabilidade | Arquivo |
|------------------|---------|
| Carregar `.env` e settings | [`src/utils/config.py`](src/utils/config.py) |
| OAuth2 client credentials | [`src/integrations/mb_oauth.py`](src/integrations/mb_oauth.py) |
| Ordens e saldo MB | [`src/trading/broker.py`](src/trading/broker.py) |
| Execução HTTP opcional | [`src/tgr01/live_execute.py`](src/tgr01/live_execute.py) |
| Ponte Electron | [`gui/bridge.py`](gui/bridge.py) |
| LM Studio (HTTP, sem GGUF local) | [`src/utils/lm_studio_loader.py`](src/utils/lm_studio_loader.py), [`src/tgr01/orchestrator.py`](src/tgr01/orchestrator.py) |

Regra: novas chamadas autenticadas ao MB devem reutilizar `get_oauth_client_from_env()` e `MBBroker`, não duplicar `requests` com credenciais espalhadas.

## Layout útil

- Dependências Python: pasta [`requirements/`](requirements/).
- Scripts e `.bat`: pasta [`scripts/`](scripts/) (ver [`scripts/README.md`](scripts/README.md)).
- Documentação interna e OpenAPI: [`docs/`](docs/).

## LM Studio (`docs-main`)

Documentação de referência no repositório: pasta [`docs-main/docs-main`](docs-main/docs-main) (espelho da árvore de docs do LM Studio).

- **Subir o servidor local:** [`docs-main/docs-main/3_cli/1_serve/server-start.md`](docs-main/docs-main/3_cli/1_serve/server-start.md) — comando `lms server start`; flags `--port` (padrão pode ser a última porta usada) e `--cors` se precisar de browser/extensões.
- **TGR-01:** por padrão `LM_STUDIO_ENABLED` vem **habilitado** (tríade via `POST …/v1/chat/completions` e descarregamento com `POST …/api/v1/models/unload`). Para usar só GGUF local com `LLMLoader`, defina `LM_STUDIO_ENABLED=false` no [`.env`](.env). Variáveis em [`src/utils/config.py`](src/utils/config.py) e template em [`.env.example`](.env.example). Ajuste `LM_STUDIO_BASE_URL` (e opcionalmente `LM_STUDIO_ORIGIN`) se mudar a porta do `lms server start`.

## Commits e histórico no GitHub

- Prefira **uma ideia por commit** (facilita revisão e `git blame`).
- **Primeira linha** da mensagem: imperativo curto em português, ~50–72 caracteres (ex.: `Corrige carregamento de settings no orchestrator`).
- **Corpo** (opcional): explique *por que* a mudança importa para quem clona o repo (impacto, riscos, como testar).
- Evite mensagens vazias do tipo `fix`, `update` ou `changes` sem contexto — no portfólio, o histórico ajuda a entender o projeto.
- **Primeiro push** do repositório pode ser um único commit amplo (ex.: `Commit inicial: TGR-01, README e .gitignore`), desde que o README já descreva o conjunto.

## Antes de cada push (nada comprometedor)

1. Rode `git status` e confirme que **não** há staged: `.env`, `logs/`, `.venv/`, `*.gguf`, caches de teste ou `gui/node_modules/`.
2. Revise `git diff --staged` (ou o equivalente na sua UI): nenhuma string que pareça **segredo** (client secret completo, token, PIN, `Bearer …` longo) pode subir.
3. Faça uma busca rápida no diff por padrões como `MB_CLIENT_SECRET=`, `api_key` com valor real ou caminhos absolutos do seu usuário em arquivos que não deveriam tê-los.
4. Se um segredo **já entrou** no histórico público: revogue a credencial na origem e só então considere limpar histórico (`git filter-repo`, etc.) — apagar no próximo commit **não** remove o vazamento antigo.

## Checklist antes de considerar alterações “prontas”

1. Diff pequeno e focado; evite refatorar oauth/broker/config no mesmo changeset que UI, salvo necessidade.
2. Modo LIVE: testar primeiro com `ENABLE_LIVE_TRADING=false` no `.env`; só depois habilite ordens reais.
3. Smoke OAuth local (não imprime segredos):

   ```bash
   # Na raiz do repositório, com venv ativado:
   PYTHONPATH=. python -m src.tools.smoke_mb
   ```

   Código de saída `0` = token obtido; `1` = falha ou `.env` incompleto.

4. Com o servidor FastAPI ligado: `GET http://127.0.0.1:8000/mb-config` deve retornar apenas flags (`mb_client_configured`, etc.), nunca valores de chave.

## Smoke test MB

Ver [`src/tools/smoke_mb.py`](src/tools/smoke_mb.py).
