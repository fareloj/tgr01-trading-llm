import time
import requests
from typing import Dict, Any, Optional
from loguru import logger
from src.utils.config import settings
from src.integrations.mb_oauth import get_oauth_client_from_env


class Broker:
    def get_portfolio(self) -> Dict[str, Any]:
        raise NotImplementedError

    def place_market_order(self, symbol: str, side: str, qty: Optional[float] = None, value_brl: Optional[float] = None) -> Dict[str, Any]:
        raise NotImplementedError


class DemoBroker(Broker):
    def __init__(self, portfolio_ref: Dict[str, Any], price_fn):
        self.portfolio = portfolio_ref
        self.price_fn = price_fn

    def get_portfolio(self) -> Dict[str, Any]:
        return {
            "mode": "demo",
            "capital": float(self.portfolio.get("capital", 0.0)),
            "assets": dict(self.portfolio.get("assets", {})),
            "timestamp": int(time.time()),
        }

    def place_market_order(self, symbol: str, side: str, qty: Optional[float] = None, value_brl: Optional[float] = None) -> Dict[str, Any]:
        side = side.lower()
        price = self.price_fn(symbol.split("-")[0])
        if price <= 0:
            return {"status": "error", "message": "Preço inválido para execução demo"}

        capital = float(self.portfolio.get("capital", 0.0))
        assets = self.portfolio.setdefault("assets", {})
        base = symbol.split("-")[0]

        if side == "buy":
            spend = float(value_brl or 0.0)
            if spend <= 0 and qty is not None:
                spend = qty * price
            if spend > capital:
                spend = capital
            btc_qty = spend / price if price > 0 else 0.0
            self.portfolio["capital"] = capital - spend
            assets[base] = assets.get(base, 0.0) + btc_qty
            return {"status": "filled", "side": "buy", "price": price, "qty": btc_qty, "spent_brl": spend}

        if side == "sell":
            hold = assets.get(base, 0.0)
            sell_qty = float(qty if qty is not None else hold)
            if sell_qty > hold:
                sell_qty = hold
            received = sell_qty * price
            self.portfolio["capital"] = capital + received
            assets[base] = max(0.0, hold - sell_qty)
            return {"status": "filled", "side": "sell", "price": price, "qty": sell_qty, "received_brl": received}

        return {"status": "error", "message": "Lado inválido"}


class MBBroker(Broker):
    def __init__(self):
        self.base_url = "https://api.mercadobitcoin.net/api/v4"
        self._token: Optional[str] = None
        self._token_exp: float = 0.0
        self._account_id: Optional[str] = None

    def _auth_header(self) -> Dict[str, str]:
        now = time.time()
        if not self._token or now >= self._token_exp:
            oauth = get_oauth_client_from_env()
            token = oauth.get_access_token()
            self._token = token
            # Alinha ao expires_in da API (via MBOAuthClient), evitando TTL fixo de 50 min incorreto.
            self._token_exp = max(oauth.access_token_expires_at, now + 60.0)
        return {"Authorization": f"Bearer {self._token}"}

    def _get_account_id(self) -> str:
        if self._account_id:
            return self._account_id
        headers = {**self._auth_header(), "Accept": "application/json"}
        r = requests.get(f"{self.base_url}/accounts", headers=headers, timeout=15)
        r.raise_for_status()
        accounts = r.json()
        if not isinstance(accounts, list) or not accounts:
            raise RuntimeError("Nenhuma conta retornada pelo Mercado Bitcoin")
        account_id = (accounts[0] or {}).get("id") if isinstance(accounts[0], dict) else None
        if not account_id:
            raise RuntimeError("Resposta inesperada do endpoint /accounts (sem id)")
        self._account_id = str(account_id)
        return self._account_id

    def get_portfolio(self) -> Dict[str, Any]:
        headers = {**self._auth_header(), "Accept": "application/json"}
        account_id = self._get_account_id()
        r = requests.get(f"{self.base_url}/accounts/{account_id}/balances", headers=headers, timeout=15)
        r.raise_for_status()
        balances = r.json()
        all_assets: Dict[str, float] = {}
        crypto_assets: Dict[str, float] = {}
        brl_available = 0.0
        if isinstance(balances, list):
            for item in balances:
                if not isinstance(item, dict):
                    continue
                sym = str(item.get("symbol") or "").upper()
                available = float(item.get("available") or 0)
                if sym == "BRL":
                    brl_available = available
                elif sym:
                    all_assets[sym] = available
                    if sym in ["BTC", "ETH", "SOL"]:
                        crypto_assets[sym] = available
        return {
            "mode": "live",
            "account_id": account_id,
            "capital_brl": brl_available,
            "assets": crypto_assets,
            "assets_all": all_assets,
            "raw": balances,
            "timestamp": int(time.time()),
        }

    def place_market_order(self, symbol: str, side: str, qty: Optional[float] = None, value_brl: Optional[float] = None) -> Dict[str, Any]:
        account_id = self._get_account_id()
        headers = {**self._auth_header(), "Content-Type": "application/json", "Accept": "application/json"}
        payload: Dict[str, Any] = {
            "type": "market",
            "side": side.lower(),
            "async": False,
        }
        if payload["side"] == "buy":
            cost = float(value_brl or 0.0)
            if cost <= 0:
                raise RuntimeError("Para BUY market no MB é necessário value_brl (cost) > 0")
            payload["cost"] = cost
        elif payload["side"] == "sell":
            if qty is None or float(qty) <= 0:
                raise RuntimeError("Para SELL market no MB é necessário qty > 0")
            payload["qty"] = str(qty)
        else:
            raise RuntimeError("side inválido (use buy/sell)")

        url = f"{self.base_url}/accounts/{account_id}/{symbol}/orders"
        r = requests.post(url, json=payload, headers=headers, timeout=20)
        if not r.ok:
            logger.error(f"Falha ao enviar ordem MB: {r.status_code} {r.text}")
            return {"status": "error", "message": f"{r.status_code} {r.text}", "payload": payload}
        return {"status": "submitted", "payload": payload, "response": r.json()}
