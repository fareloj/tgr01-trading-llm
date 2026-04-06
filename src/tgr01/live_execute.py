"""Execução LIVE no Mercado Bitcoin com limites de config (cooldown, teto por hora, BRL min/max)."""

import time
from typing import Any, Dict, List, Optional

from loguru import logger

from src.trading.broker import MBBroker
from src.utils.config import settings

_broker: Optional[MBBroker] = None
_last_order_ts = 0.0
_order_timestamps_hour: List[float] = []


def _get_broker() -> MBBroker:
    global _broker
    if _broker is None:
        _broker = MBBroker()
    return _broker


def execute_market_order(
    ticker: str,
    side: str,
    value_brl: Optional[float] = None,
    qty: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Envia ordem market no MB. Exige ENABLE_LIVE_TRADING e credenciais .env.
    ticker: BTC | ETH | SOL (par BRL no MB).
    """
    if not settings.ENABLE_LIVE_TRADING:
        return {"status": "error", "message": "ENABLE_LIVE_TRADING não está ativo no .env"}

    if not settings.MB_CLIENT_ID or not settings.MB_CLIENT_SECRET:
        return {"status": "error", "message": "MB_CLIENT_ID / MB_CLIENT_SECRET ausentes"}

    t = (ticker or "").strip().upper()
    if t not in ("BTC", "ETH", "SOL"):
        return {"status": "error", "message": "Use ticker BTC, ETH ou SOL para pares -BRL no MB"}

    side_l = (side or "").strip().lower()
    if side_l not in ("buy", "sell"):
        return {"status": "error", "message": "side deve ser buy ou sell"}

    now = time.time()
    global _last_order_ts, _order_timestamps_hour
    _order_timestamps_hour = [x for x in _order_timestamps_hour if (now - x) <= 3600.0]
    if len(_order_timestamps_hour) >= int(settings.LIVE_MAX_ORDERS_PER_HOUR):
        return {"status": "error", "message": "Limite LIVE_MAX_ORDERS_PER_HOUR atingido"}

    if (now - float(_last_order_ts)) < float(settings.LIVE_ORDER_COOLDOWN_SEC):
        return {"status": "error", "message": f"Cooldown LIVE_ORDER_COOLDOWN_SEC ({settings.LIVE_ORDER_COOLDOWN_SEC}s)"}

    symbol = f"{t}-BRL"
    br = _get_broker()

    try:
        if side_l == "buy":
            v = float(value_brl or 0.0)
            v = max(float(settings.LIVE_MIN_ORDER_BRL), min(v, float(settings.LIVE_MAX_ORDER_BRL)))
            if v < float(settings.LIVE_MIN_ORDER_BRL):
                return {"status": "error", "message": "value_brl abaixo de LIVE_MIN_ORDER_BRL"}
            out = br.place_market_order(symbol=symbol, side="buy", value_brl=v)
        else:
            q = float(qty or 0.0)
            if q <= 0:
                return {"status": "error", "message": "Para sell informe qty > 0"}
            out = br.place_market_order(symbol=symbol, side="sell", qty=q)

        _last_order_ts = now
        _order_timestamps_hour.append(now)
        return {"status": "ok", "result": out}
    except Exception as e:
        logger.exception("execute_market_order")
        return {"status": "error", "message": str(e)}
