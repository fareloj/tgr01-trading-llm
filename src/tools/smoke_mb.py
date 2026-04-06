"""
Smoke test: obtém access_token OAuth do Mercado Bitcoin sem imprimir segredos ou o token.

Uso (na raiz do projeto, ex.: d:\\IA):

    set PYTHONPATH=d:\\IA
    python -m src.tools.smoke_mb

Código de saída: 0 = sucesso, 1 = falha.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main() -> int:
    root = _project_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    from dotenv import load_dotenv

    env_file = root / ".env"
    load_dotenv(dotenv_path=str(env_file), encoding="utf-8-sig")

    from src.utils.config import get_settings, refresh_settings

    refresh_settings()
    s = get_settings()

    if not s.MB_CLIENT_ID or not s.MB_CLIENT_SECRET:
        print("FAIL: MB_CLIENT_ID / MB_CLIENT_SECRET ausentes (verifique .env na raiz do projeto).", file=sys.stderr)
        return 1

    try:
        from src.integrations.mb_oauth import get_oauth_client_from_env

        client = get_oauth_client_from_env()
        token = client.get_access_token()
        if token and isinstance(token, str) and len(token.strip()) >= 20:
            print("OK: token OAuth obtido (valor não exibido por segurança).")
            return 0
        print("FAIL: resposta sem access_token utilizável.", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
