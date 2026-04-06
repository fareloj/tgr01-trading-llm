import time
import requests
from loguru import logger
from src.utils.config import settings


class MBOAuthClient:
    def __init__(self, client_id: str = None, client_secret: str = None, base_url: str = "https://api.mercadobitcoin.net"):
        self.client_id = (client_id or settings.MB_CLIENT_ID or "").strip()
        self.client_secret = (client_secret or settings.MB_CLIENT_SECRET or "").strip()
        
        if not self.client_id or not self.client_secret:
            raise RuntimeError("MB_CLIENT_ID/MB_CLIENT_SECRET não configurados no arquivo .env")
            
        self.base_url = base_url.rstrip("/")
        self._access_token = None
        self._access_token_exp = 0.0

    @property
    def access_token_expires_at(self) -> float:
        """Timestamp Unix em que o access_token atual deixa de ser considerado válido (margem já aplicada)."""
        return float(self._access_token_exp)

    def get_access_token(self) -> str:
        now = time.time()
        if self._access_token and now < self._access_token_exp:
            return self._access_token

        scope = (settings.MB_SCOPE or "global").strip()
        url_primary = f"{self.base_url}/oauth2/token"
        payload = {"grant_type": "client_credentials"}
        if scope:
            payload["scope"] = scope
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        }
        payload_res = None
        r = requests.post(url_primary, data=payload, auth=(self.client_id, self.client_secret), headers=headers, timeout=20)
        if r.status_code >= 400:
            r = requests.post(
                url_primary,
                data={**payload, "client_id": self.client_id, "client_secret": self.client_secret},
                headers=headers,
                timeout=20,
            )
        if r.status_code >= 400:
            msg = f"{r.status_code} {r.text}"
            try:
                err_json = r.json()
                if isinstance(err_json, dict):
                    code = err_json.get("code")
                    message = err_json.get("message")
                    err_simple = err_json.get("data", {}).get("error") if isinstance(err_json.get("data"), dict) else None
                    err_desc = err_json.get("data", {}).get("error_description") if isinstance(err_json.get("data"), dict) else None
                    parts = [str(x) for x in [code, err_simple, message, err_desc] if x]
                    if parts:
                        msg = f"{r.status_code} - " + " | ".join(parts)
            except Exception:
                pass
            logger.error(f"MB OAuth erro: {msg}")
            raise RuntimeError(msg)
        payload_res = r.json()

        token = payload_res.get("access_token")
        expires_in = float(payload_res.get("expires_in") or 0)
        if not token:
            raise RuntimeError("MB oauth2/token não retornou access_token")

        self._access_token = token
        self._access_token_exp = now + max(0.0, expires_in - 30.0)
        return token


def get_oauth_client_from_env() -> MBOAuthClient:
    return MBOAuthClient()
