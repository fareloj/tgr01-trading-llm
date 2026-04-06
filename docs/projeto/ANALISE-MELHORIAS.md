# Análise de riscos, bugs potenciais e fragilidades — TGR-01

Documento gerado por revisão estática do código do projeto (excluindo `node_modules`, `.venv` e a árvore `docs-main`, que parece documentação de terceiros). **Nenhuma alteração foi feita no código**; abaixo está o que vale melhorar e o motivo.

---

## Crítico ou alto impacto

### 1. Expiração do token OAuth no `MBBroker` ignora o `expires_in` da API

**Onde:** `src/trading/broker.py` — `_auth_header` define `_token_exp = now + 50 * 60` após cada obtenção de token.

**Por quê:** O cliente OAuth em `src/integrations/mb_oauth.py` já calcula expiração com base em `expires_in` (menos margem). O broker, porém, assume ~50 minutos fixos. Se a API devolver TTL menor (ex.: 15 minutos), o processo pode continuar usando um token inválido até a próxima “renovação” artificial, gerando falhas intermitentes ou erros 401 sem retry automático.

**Melhoria:** Alinhar a expiração do broker ao valor retornado pelo token (ou reutilizar o cache/exp do `MBOAuthClient` de forma explícita) e tratar 401 com refresh.

---

### 2. Lógica morta no carregamento de modelos grandes (`LLMLoader`)

**Onde:** `src/utils/llm_loader.py` — blocos `if file_size_gb > 10` seguido de `elif file_size_gb > 13`.

**Por quê:** Qualquer arquivo com mais de 10 GB já entra no primeiro `if`; o `elif > 13` **nunca executa**. O aviso “crítico” e o ajuste agressivo para modelos muito grandes não rodam como pretendido.

**Melhoria:** Inverter a ordem (tratar `> 13` antes de `> 10`) ou usar `if/elif` com faixas disjuntas.

---

### 3. `MathAnalystAgent` pode lançar `IndexError` com série vazia

**Onde:** `src/trading/math_analyst.py` — uso de `stats[-1]` e `json.dumps(stats[-1], ...)` após `tail(24)`.

**Por quê:** Se o Yahoo Finance falhar, o CSV de fallback falhar e o DataFrame ficar vazio, ou se `calculate_indicators()`/`dropna` eliminar todas as linhas, `stats` fica vazio e `stats[-1]` quebra o pipeline inteiro da Tríade.

**Melhoria:** Checar `if not stats` (ou `df_indicators.empty`) e retornar um dict de “dados insuficientes” sem chamar o LLM com snapshot inválido, ou pular indicadores com mensagem clara.

---

### 4. Modo LIVE e API HTTP sem camada de autenticação

**Onde:** `src/server/llm_server.py` — `POST /execute` habilitado por `ENABLE_LIVE_TRADING`.

**Por quê:** Em máquinas onde a porta 8000 esteja exposta (VPN, rede local, binding incorreto), qualquer cliente que alcance o host pode tentar ordens reais, já que não há API key, JWT ou restrição de origem documentada.

**Melhoria:** Autenticação mínima (token em header), binding apenas em `127.0.0.1` documentado, ou middleware de rede (firewall) como requisito explícito no README.

---

## Médio impacto / estruturas frágeis

### 5. Caminhos e diretório de trabalho (`cwd`)

**Onde:** `src/trading/math_analyst.py` — `data/...` relativo; `src/utils/config.py` — defaults `d:\IA\models`, `FIXED_MODELS` com caminhos absolutos fixos.

**Por quê:** Em outro PC, usuário ou serviço iniciando o Python fora da raiz do projeto, arquivos temporários e modelos “somem” ou o registry não acha GGUF.

**Melhoria:** Resolver `data/` em relação à raiz do projeto (como `bridge.py` faz com `BASE_DIR`) e evitar caminhos absolutos de um único drive nos defaults; priorizar `.env` e `BASE_MODELS_DIR`.

---

### 6. Scraping de notícias acoplado ao HTML atual dos sites

**Onde:** `src/utils/news_scraper.py`.

**Por quê:** Seletores (`h3`, `span.post-card-inline__title`) quebram com redesign; não há checagem sistemática de `response.ok` antes do parse em todos os fluxos.

**Melhoria:** Validar status HTTP, timeouts e fallback explícito; considerar RSS/API estável em vez de parsing frágil.

---

### 7. `TechnicalAnalysis` com DataFrame vazio ou muito curto

**Onde:** `src/trading/technical_analysis.py` — após `dropna`, vários indicadores exigem janelas (20, 50, 200 períodos).

**Por quê:** Poucas barras ou série toda inválida pode gerar colunas só com `NaN` ou exceções em bibliotecas `ta`, derrubando o Math.

**Melhoria:** Validar número mínimo de linhas antes de calcular indicadores “pesados” (SMA 200, Ichimoku, etc.) ou degradar para subconjunto de indicadores.

---

### 8. Parsing de JSON na entrada da `bridge` (stdin)

**Onde:** `gui/bridge.py` — `re.search(r'(\{.*\})', line)`.

**Por quê:** O `.*` é guloso; linhas com mais de um objeto JSON ou chaves `}` dentro de strings podem gerar extração errada ou falha de `json.loads`.

**Melhoria:** Preferir delimitadores claros (tamanho + payload) ou parser incremental; ou exigir uma linha puramente JSON sem lixo.

---

### 9. Resposta HTTP do `/step` com erro ainda em 200 OK

**Onde:** `src/server/llm_server.py` — `post_step` retorna `{"error": "..."}` no corpo em caso de falha.

**Por quê:** Clientes genéricos que só olham status HTTP tratam como sucesso; a UI HTTP em `gui/main.js` (quando `USE_HTTP_SERVER`) pode exibir estado inconsistente.

**Melhoria:** Usar `HTTPException` ou códigos 4xx/5xx alinhados ao tipo de erro, ou documentar contrato “sempre verificar `error` no JSON”.

---

### 10. Dupla carga de `.env` e ordem de imports

**Onde:** `src/utils/config.py` carrega `.env` no import; `llm_server.py` e `gui/bridge.py` chamam `load_dotenv` + `refresh_settings()` de novo.

**Por quê:** Em geral está mitigado com `refresh_settings`, mas qualquer módulo que leia `settings` antes de um segundo `load_dotenv` pode ver valores antigos — padrão fácil de quebrar em testes ou scripts ad-hoc.

**Melhoria:** Um único ponto de bootstrap de ambiente (função `init_env()` chamada antes de qualquer `Settings()`).

---

### 11. Mensagem de erro inconsistente com o nome da variável de ambiente

**Onde:** `src/tgr01/live_execute.py` — texto menciona `LIVE_MAX_ORDERS_POR_HORA` enquanto a configuração real é `LIVE_MAX_ORDERS_PER_HOUR`.

**Por quê:** Confunde quem ajusta o `.env` e o suporte.

**Melhoria:** Alinhar a string ao nome real da variável.

---

### 12. LM Studio com dois modelos (Math vs CIO)

**Onde:** `src/tgr01/orchestrator.py` — comentário de aviso quando `cio_id != math_id`.

**Por quê:** Depende do comportamento do servidor LM Studio (troca de modelo por requisição vs um modelo carregado por vez). Em configurações erradas, a fase CIO pode rodar no mesmo modelo da fase Math sem falha explícita.

**Melhoria:** Validar na inicialização (ex.: checagem opcional de `/v1/models`) ou documentar requisitos mínimos do servidor; falhar cedo se só um modelo estiver disponível e IDs forem diferentes.

---

## Segurança e qualidade (Electron / DX)

### 13. Electron com `nodeIntegration: true` e `contextIsolation: false`

**Onde:** `gui/main.js`.

**Por quê:** Expõe superfície grande se a janela carregar conteúdo remoto ou XSS no `index.html`; não é o padrão recomendado pelo Electron.

**Melhoria:** `contextIsolation: true`, preload com `contextBridge`, e `nodeIntegration: false` para a página.

---

### 14. DevTools abertos por padrão

**Onde:** `gui/main.js` — `openDevTools()`.

**Por quê:** Adequado para desenvolvimento; em build de uso diário polui UX e amplia superfície de inspeção.

**Melhoria:** Condicionar a flag de ambiente ou build (dev vs prod).

---

## Menor impacto / dívida técnica

### 15. `except: pass` ao extrair scores (News/Math)

**Onde:** `src/trading/news_analyst.py`, `src/trading/math_analyst.py`.

**Por quê:** Falhas de regex ou tipos estranhos somem sem log; dificulta depuração quando o modelo não segue o formato.

**Melhoria:** Log em nível debug ou valor sentinela documentado.

---

### 16. `_mb_private_post` na `Bridge` é placeholder

**Onde:** `gui/bridge.py`.

**Por quê:** Comentário diz que é simulação; convive com `MBBroker` real em outro fluxo. Risco de alguém assumir que “privado MB” está implementado na bridge.

**Melhoria:** Remover ou renomear para deixar explícito que execução real passa por `MBBroker` / `live_execute`.

---

### 17. Arquivo de smoke temporário no repositório

**Onde:** `_tmp_api_smoke.py` (próprio arquivo indica apagar após debug).

**Por quê:** Polui a raiz e pode rodar testes acidentais contra API/broker.

**Melhoria:** Mover para `scripts/` com nome claro ou integrar a pytest com mocks.

---

### 18. Divergência entre `requirements/requirements.txt` e `requirements/requirements.runtime.txt`

**Onde:** raiz do projeto.

**Por quê:** Quem instala só `requirements/requirements.txt` pode não ter `requests`, `psutil`, `gputil`, etc., que a bridge e o broker precisam.

**Melhoria:** Documentar qual arquivo usar para “app + GUI” vs “treino” ou unificar com extras opcionais.

---

### 19. Type hints dos agentes com `loader: LLMLoader`

**Onde:** `src/trading/execution_agent.py`, `news_analyst.py`, `math_analyst.py`.

**Por quê:** Em runtime aceita `LMStudioLoader`, mas o tipo diz só `LLMLoader`; ferramentas estáticas e leitores do código podem inferir errado.

**Melhoria:** Protocolo ou `Union[LLMLoader, LMStudioLoader]` / `typing.Protocol` com `generate`.

---

## Resumo

| Área              | Risco principal                                      |
|-------------------|------------------------------------------------------|
| OAuth / MB        | TTL do token no broker vs API                        |
| LLM load          | Branch de modelo grande nunca executada              |
| Math pipeline     | IndexError com dados vazios                          |
| Segurança rede    | `/execute` sem auth se porta exposta                 |
| Deploy / paths    | `cwd` e caminhos `d:\...` hardcoded                  |
| Notícias          | Scraping quebrável                                   |
| Electron          | Integração insegura e DevTools sempre on             |

Este arquivo lista **recomendações**; priorize OAuth, dados vazios no Math, expiração de token e superfície da API LIVE conforme seu uso real (local only vs rede).
