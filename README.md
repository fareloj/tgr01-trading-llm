# TGR-01

Projeto de **análise e orquestração com LLMs** integrado a dados de mercado, com servidor **FastAPI** (`llm_server`), uso opcional de **LM Studio** (API compatível com OpenAI) ou modelos **GGUF** locais via `llama-cpp-python`, e fluxos relacionados ao **Mercado Bitcoin** (OAuth) para execução em modo controlado.

## O que você encontra aqui

- `src/` — núcleo Python (orquestrador, broker MB, carregamento de modelos, servidor HTTP).
- `gui/` — interface e ponte (Electron/Python); dependências Node ficam em `gui/node_modules/` (não versionadas).
- `.env.example` — modelo de variáveis de ambiente **sem segredos**; copie para `.env` e preencha na sua máquina.
- `docs-main/` — documentação de referência (incluindo LM Studio CLI).
- [CONTRIBUTING.md](CONTRIBUTING.md) — como contribuir, padrão de commits e checklist antes do push.

## Pré-requisitos

- **Python 3.10+** (recomendado verificar com `python --version`).
- Opcional: **LM Studio** com servidor local, ou caminhos para arquivos **`.gguf`** (não entram no Git — veja `.gitignore`).
- Para desenvolvimento com testes/ferramentas extras: ver `requirements-dev.txt`.

## Como rodar (visão geral)

Na **raiz do repositório** (pasta onde estão `src/` e `requirements.txt`):

1. Criar e ativar um ambiente virtual:

   ```bash
   python -m venv .venv
   # Linux/macOS:
   source .venv/bin/activate
   # Windows (cmd):
   .venv\Scripts\activate.bat
   ```

2. Instalar dependências:

   ```bash
   pip install -r requirements.txt
   ```

   Instalação mínima para servidor + MB: você pode preferir `pip install -r requirements.runtime.txt` se quiser menos pacotes de ML/RAG.

3. Configurar variáveis:

   ```bash
   cp .env.example .env
   ```

   Edite **`.env`** com seus caminhos locais e credenciais. **Não commite** o arquivo `.env` (já está no `.gitignore`).

4. Subir o servidor HTTP (exemplo):

   ```bash
   uvicorn src.server.llm_server:app --reload --host 127.0.0.1 --port 8000
   ```

Ajuste host/porta conforme sua necessidade. Detalhes de LM Studio, GGUF e OAuth MB estão em [`.env.example`](.env.example) e em [CONTRIBUTING.md](CONTRIBUTING.md).

## Segurança e portfólio

- **Nunca** publique no GitHub: `MB_CLIENT_SECRET`, PIN da API, tokens, chaves de API ou cópias do seu `.env`.
- Não commite **modelos `.gguf`** (são grandes e locais); o repositório ignora `*.gguf`.
- Pastas **`outputs/checkpoint-*`** (adaptadores `.safetensors`, `optimizer.pt`, etc.) ficam **fora do Git**: o GitHub recusa arquivos acima de **100 MB** por arquivo. Gere de novo localmente após clonar, se precisar.
- Prefira exemplos **genéricos** em documentação (caminhos como `/caminho/para/modelos`, não discos ou usuários reais).

Se algo sensível tiver sido commitado por engano, **revogue e gere novas credenciais** no provedor (ex.: Mercado Bitcoin) e trate a remoção do histórico com cuidado (ferramentas tipo `git filter-repo` ou suporte do GitHub).

## Licença e contribuição

Este repositório está sob licença **proprietária** (texto em **português e inglês** no arquivo [LICENSE](LICENSE)): consulta pública permitida; **não** autoriza copiar, modificar ou redistribuir o código sem permissão por escrito.

Sugestões ou melhorias: leia [CONTRIBUTING.md](CONTRIBUTING.md) — o titular decide se aceita contribuições e sob quais termos.
