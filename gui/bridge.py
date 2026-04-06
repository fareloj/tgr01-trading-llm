import os
import sys
import contextlib

# 0. DEFINIÇÃO DA RAIZ DO PROJETO (Deve vir antes de tudo)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

# .env na raiz do projeto ANTES de instanciar Settings (credenciais MB / modelos)
from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"), encoding="utf-8-sig")

import src.utils.config as _cfg
from src.utils.config import refresh_settings

refresh_settings()
# Sempre o objeto atual após refresh (evita referência obsoleta ao primeiro Settings()).
settings = _cfg.settings

# 1. DESATIVAÇÃO RADICAL DE AVISOS
os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"
os.environ["PYTHONWARNINGS"] = "ignore"

# Patch radical para silenciar o stderr durante imports de bibliotecas barulhentas
# DESATIVADO TEMPORARIAMENTE PARA DEBUG
@contextlib.contextmanager
def silence_stderr():
    yield

with silence_stderr():
    import json
    import time
    import pandas as pd
    import numpy as np
    import threading
    import psutil
    import GPUtil
    import yfinance as yf
    import requests
    import re
    from loguru import logger

# Lock para sincronizar o stdout e evitar corrupção de JSON
stdout_lock = threading.Lock()

def safe_print(data):
    """Imprime JSON no stdout de forma segura entre threads."""
    try:
        with stdout_lock:
            msg = json.dumps(data)
            sys.stdout.write(msg + "\n")
            sys.stdout.flush()
    except Exception as e:
        logger.error(f"Erro no safe_print: {e}")

# 2. REDIRECIONAR LOGS PARA UM ARQUIVO (Evita poluir o stdout da interface)
logger.remove()
logger.add(os.path.join(BASE_DIR, "logs", "bridge.log"), rotation="10 MB", level="INFO")

# Configuração de caminhos
MODELS_DIR = os.path.join(BASE_DIR, "models", "trained_models")
GGUF_DIR = os.path.join(BASE_DIR, "models", "GGUF")
TRAINED_DIR = MODELS_DIR
TRIADE_DIR = MODELS_DIR

# ADICIONA DIRETÓRIO DE MODELOS AO PATH PARA GARANTIR DETECÇÃO
if os.path.exists(TRIADE_DIR) and TRIADE_DIR not in sys.path:
    sys.path.append(TRIADE_DIR)

# Adiciona o caminho do CUDA bin ao PATH para o Windows carregar as DLLs
cuda_path = settings.CUDA_PATH
if os.path.exists(cuda_path):
    if cuda_path not in os.environ["PATH"]:
        os.environ["PATH"] = cuda_path + os.pathsep + os.environ["PATH"]
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(cuda_path)
        except:
            pass

# Importação do agente e do loader com silenciamento radical
# Removido silence_stderr para debug via terminal
from src.tgr01.decision_parser import parse_cio_decision
from src.tgr01.model_registry import (
    list_gguf_basenames,
    resolve_cio_model_path,
    resolve_fallback_stable_path,
    resolve_gguf_path,
    resolve_math_model_path,
)
from src.tgr01.orchestrator import run_triade_sequential
from src.trading.broker import DemoBroker, MBBroker

class Bridge:
    def __init__(self):
        # Caminhos GGUF resolvidos via registry (.env MATH_MODEL_PATH / CIO_MODEL_PATH ou busca nas pastas)
        self.deepseek_14b_path = resolve_cio_model_path(None)
        self.qwen_14b_path = resolve_math_model_path(None)
        
        if not self.deepseek_14b_path:
            logger.warning("DeepSeek-R1 14B não encontrado! Verifique as pastas GGUF/trained_models.")
        if not self.qwen_14b_path:
            logger.warning("Qwen 14B não encontrado! Verifique as pastas GGUF/trained_models.")
        
        self.trading_window_end = 0 # Timestamp de quando a janela acaba
        self.current_analyst_report = None
        
        self.portfolio = {"capital": 100.0, "assets": {}}
        self.last_prices = {} # Armazena o último preço conhecido de cada ativo
        self.history = [100.0]
        self.target_profit = 800.0
        self.initial_capital = 100.0
        self.timeframe = 30 # Dias padrão
        self.monitoring = True
        self.current_step = 0
        self.sim_data = None
        self.difficulty = "normal"
        self.last_decision = None # Para sistema de aprendizado por reflexão
        self.last_trade_time = 0 # Proteção contra Overtrading (Cooldown)
        self.consecutive_buys = 0 # Contador de compras seguidas sem venda
        self.user_guidance = "" # Dicas e opiniões do usuário
        self.cached_indicators = {"btc_change": 0, "sp500_change": 0, "whale_alert": "Normal"}
        self.last_indicator_update = 0
        self.fx_last_update = 0
        self.cached_usdbrl = 0.0
        self.account_mode = "demo"
        self.auto_execute = False
        self.last_live_sync = 0.0
        self.last_live_order_ts = 0.0
        self.live_order_timestamps = []
        # Atualização periódica do BTC para a interface (evita preço defasado)
        self._btc_price_poll_interval_sec = 10.0
        self._broker_demo = DemoBroker(self.portfolio, self._get_live_price_internal)
        self._broker_live = None
        
        # Carregar chaves da API do Mercado Bitcoin via Settings
        self.mb_client_id = settings.MB_CLIENT_ID
        self.mb_client_secret = settings.MB_CLIENT_SECRET
        self.mb_api_pin = settings.MB_API_PIN

        # Garante que o Llama-3 seja o padrão se os outros falharem
        self.default_model = "meta-llama-3-8b-instruct.Q4_K_M.gguf"

        if not self.mb_client_id or not self.mb_client_secret:
            logger.warning("MB_CLIENT_ID/MB_CLIENT_SECRET não encontrados no .env. A autenticação do Mercado Bitcoin pode não funcionar.")
        elif not self.mb_api_pin:
            logger.warning("MB_API_PIN não encontrado no .env. Endpoints privados que exigem PIN podem falhar.")

        self.fixed_models = settings.FIXED_MODELS
        
        try:
            # Inicia thread de monitoramento de hardware
            self.monitor_thread = threading.Thread(target=self._monitor_hardware, daemon=True)
            self.monitor_thread.start()

            self._btc_price_thread = threading.Thread(target=self._btc_price_poll_loop, daemon=True)
            self._btc_price_thread.start()
            
            # Envia lista de modelos inicial
            self._send_model_list()
            self.log_status("Bridge TGR-01 (Triade sequencial Math→CIO) inicializada com sucesso.")
            sys.stdout.flush()
        except Exception as e:
            logger.error(f"Erro na inicialização da Bridge: {e}")

    def _mb_symbol(self, ticker: str) -> str:
        if ticker in ["BTC", "ETH", "SOL"]:
            return f"{ticker}-BRL"
        return ""

    def _mb_public_get(self, path: str, params=None):
        url = f"https://api.mercadobitcoin.net/api/v4{path}"
        r = requests.get(url, params=params or {}, timeout=12)
        r.raise_for_status()
        return r.json()

    def _mb_private_post(self, path: str, params=None):
        if not self.mb_client_id or not self.mb_client_secret or not self.mb_api_pin:
            logger.error("Chaves da API do Mercado Bitcoin não configuradas. Não é possível fazer chamadas privadas.")
            return None

        # Esta é uma implementação de placeholder. A integração real exigiria:
        # 1. Geração de um token JWT com as credenciais.
        # 2. Assinatura da requisição com o token.
        # 3. Envio da requisição para o endpoint privado.
        logger.info(f"Simulando chamada privada ao Mercado Bitcoin: {path} com params: {params}")
        logger.info(f"Usando Client ID: {self.mb_client_id}, Client Secret: {'*' * len(self.mb_client_secret) if self.mb_client_secret else 'N/A'}, PIN: {'*' * len(self.mb_api_pin) if self.mb_api_pin else 'N/A'}")
        return {"status": "success", "message": "Chamada privada simulada com sucesso.", "path": path, "params": params}

    def run_step(self, ticker, model_name, analyst_enabled=True, history_hours=48, forecast_hours=2):
        """Executa a Tríade em sequência: um GGUF para News+Math, descarga VRAM, outro GGUF para o CIO."""
        _ = analyst_enabled
        if not self.monitoring:
            return {"type": "paused", "message": "Simulação pausada."}

        if hasattr(self, "_is_running_step") and self._is_running_step:
            return {"type": "busy", "message": "Já existe uma análise em curso."}

        self._is_running_step = True

        try:
            cio_override = (model_name or "").strip() or None
            if settings.LM_STUDIO_ENABLED:
                math_path = ""
                cio_path = ""
                m_lm = settings.LM_STUDIO_MODEL_MATH or settings.LM_STUDIO_MODEL or ""
                c_lm = settings.LM_STUDIO_MODEL_CIO or settings.LM_STUDIO_MODEL or ""
                self.log_status(
                    f"Triade via LM Studio: Math/News={m_lm or '(definir LM_STUDIO_MODEL_*)'} | "
                    f"CIO={c_lm or '(definir LM_STUDIO_MODEL_*)'}"
                )
            else:
                math_path = resolve_math_model_path(None)
                cio_path = resolve_cio_model_path(cio_override)

                if not math_path or not os.path.isfile(math_path):
                    math_path = resolve_gguf_path(cio_override) if cio_override else ""
                    if not math_path:
                        math_path = resolve_gguf_path(self.default_model) or ""
                if not cio_path or not os.path.isfile(cio_path):
                    cio_path = resolve_gguf_path(cio_override) if cio_override else ""
                    if not cio_path:
                        cio_path = resolve_fallback_stable_path()

                if not math_path or not os.path.isfile(math_path):
                    raise RuntimeError(
                        "Modelo Math/News não encontrado. Defina MATH_MODEL_PATH no .env ou coloque um GGUF Qwen em models/."
                    )
                if not cio_path or not os.path.isfile(cio_path):
                    raise RuntimeError(
                        "Modelo CIO não encontrado. Defina CIO_MODEL_PATH no .env ou selecione um GGUF na interface."
                    )

            price = self._get_live_price_internal(ticker)
            self.last_prices[ticker] = price
            market_stats = self._update_market_context(ticker)

            portfolio_context = (
                f"SALDO: R$ {self.portfolio['capital']:.2f}\n"
                f"ATIVOS: {self.portfolio['assets']}\n"
                f"PREÇO ATUAL: R$ {price:.2f}\n"
                f"CONTEXTO: BTC {market_stats['btc_change']:.2f}% | S&P500 {market_stats['sp500_change']:.2f}%"
            )

            if not settings.LM_STUDIO_ENABLED:
                self.log_status(
                    f"Triade sequencial: Math/News={os.path.basename(math_path)} | CIO={os.path.basename(cio_path)}"
                )
            self.log_status("🔍 [1/3] News + Math (modelo analista)...")
            self.log_status("⚖️ [3/3] CIO (modelo decisão)...")

            triade_out = run_triade_sequential(
                ticker=ticker,
                portfolio_context=portfolio_context,
                math_model_path=math_path,
                cio_model_path=cio_path,
                history_hours=history_hours,
                forecast_hours=forecast_hours,
                n_gpu_layers_math=settings.N_GPU_LAYERS_MATH,
                n_gpu_layers_cio=settings.N_GPU_LAYERS_CIO,
                n_ctx=settings.N_CTX,
                reference_price=price if price and price > 0 else None,
                market_stats=market_stats,
            )
            final_analysis = triade_out["final_analysis"]
            res = self._process_execution_result(ticker, price, final_analysis)

            self._is_running_step = False
            return res

        except Exception as e:
            self._is_running_step = False
            import gc

            gc.collect()
            self.log_status(f"Erro na Triade: {str(e)}")
            return {"error": str(e)}

    def _get_live_price_internal(self, ticker, *, quiet: bool = False):
        """Versão interna simplificada para buscar preço real.
        quiet=True: não registra INFO a cada chamada (útil no poll periódico de 10s)."""
        try:
            mb_symbol = self._mb_symbol(ticker)
            if mb_symbol:
                # Prioridade 1: Ticker (Endpoint oficial de preço de mercado do MB v4)
                try:
                    ticker_data = self._mb_public_get(f"/tickers", params={"symbols": mb_symbol})
                    if isinstance(ticker_data, list) and len(ticker_data) > 0:
                        price = float(ticker_data[0].get("last", 0))
                        if price > 0:
                            if not quiet:
                                logger.info(f"Preço {ticker} via MB ticker: R$ {price:.2f}")
                            return price
                except Exception:
                    pass

                # Prioridade 2: Ordem mais recente (Trades)
                try:
                    trades = self._mb_public_get(f"/{mb_symbol}/trades")
                    tds = trades.get("trades") if isinstance(trades, dict) else trades
                    if tds and isinstance(tds, list) and len(tds) > 0:
                        first_trade = tds[0]
                        raw_price = first_trade.get("price") if isinstance(first_trade, dict) else first_trade[0]
                        price = float(str(raw_price).replace(',', '.'))
                        if price > 0:
                            if not quiet:
                                logger.info(f"Preço {ticker} via MB trades: R$ {price:.2f}")
                            return price
                except Exception:
                    pass

                # Prioridade 3: Orderbook Midpoint
                try:
                    ob = self._mb_public_get(f"/{mb_symbol}/orderbook")
                    if isinstance(ob, dict):
                        bids = ob.get("bids") or []
                        asks = ob.get("asks") or []
                        if bids and asks:
                            best_bid = float(str(bids[0].get("price") if isinstance(bids[0], dict) else bids[0][0]).replace(',', '.'))
                            best_ask = float(str(asks[0].get("price") if isinstance(asks[0], dict) else asks[0][0]).replace(',', '.'))
                            price = (best_bid + best_ask) / 2.0
                            if price > 0:
                                if not quiet:
                                    logger.info(f"Preço {ticker} via MB orderbook: R$ {price:.2f}")
                                return price
                except Exception:
                    pass

            # Fallback: yfinance (converte USD -> BRL aproximado se necessário)
            if ticker in ["BTC", "ETH", "SOL"]:
                yf_ticker = ticker + "-BRL"
            else:
                yf_ticker = ticker + ".SA"
            t = yf.Ticker(yf_ticker)
            hist = t.history(period="1d")
            if not hist.empty:
                price = float(hist['Close'].iloc[-1])
                if price > 0:
                    if not quiet:
                        logger.info(f"Preço {ticker} via yfinance ({yf_ticker}): {price:.2f}")
                    return price
        except Exception as e:
            logger.warning(f"_get_live_price_internal({ticker}): {e}")
        return 0

    def _get_usdbrl_rate(self):
        now = time.time()
        if self.cached_usdbrl > 0 and (now - self.fx_last_update) < 300:
            return self.cached_usdbrl
        try:
            df = yf.download("USDBRL=X", period="2d", interval="1h", progress=False, threads=False)
            if df is None or df.empty:
                df = yf.Ticker("USDBRL=X").history(period="2d", interval="1h")
            if df is None or df.empty:
                return self.cached_usdbrl
            rate = float(df["Close"].dropna().iloc[-1])
            if rate > 0:
                self.cached_usdbrl = rate
                self.fx_last_update = now
            return self.cached_usdbrl
        except Exception:
            return self.cached_usdbrl

    def get_price_history(self, ticker: str, timeframe_days: int = 30):
        try:
            timeframe_days = int(timeframe_days) if timeframe_days else 30
        except Exception:
            timeframe_days = 30

        try:
            # --- Bloco de busca ---
            df = None
            mb_symbol = self._mb_symbol(ticker)
            
            if mb_symbol:
                now = int(time.time())
                from_ts = now - max(1, timeframe_days) * 86400
                to_ts = now
                resolution = "1d"
                if timeframe_days <= 1: 
                    resolution = "15m"
                elif timeframe_days <= 60: 
                    resolution = "1h"
                else:
                    resolution = "1d"

                try:
                    self.log_status(f"Solicitando MB: {mb_symbol} res={resolution} ({timeframe_days}d)")
                    payload = self._mb_public_get(
                        "/candles",
                        params={"symbol": mb_symbol, "resolution": resolution, "from": from_ts, "to": to_ts},
                    )
                    
                    t = payload.get("t") if isinstance(payload, dict) else None
                    if isinstance(t, list) and len(t) > 0:
                        o, h, l, c = payload.get("o"), payload.get("h"), payload.get("l"), payload.get("c")
                        candles = []
                        for i in range(len(t)):
                            candles.append({
                                "time": int(t[i]), "open": float(o[i]), "high": float(h[i]),
                                "low": float(l[i]), "close": float(c[i])
                            })
                        if candles:
                            return {"type": "price_history", "ticker": ticker, "candles": candles[-1500:]}
                except Exception as e:
                    self.log_status(f"Erro na API MB (history): {e}")

            # Fallback ou Ticker não-MB -> YFinance
            yf_ticker = f"{ticker}-BRL" if ticker in ["BTC", "ETH", "SOL"] else (ticker + ".SA" if not ticker.endswith(".SA") else ticker)
            self.log_status(f"Iniciando YFinance: {yf_ticker}...")
            try:
                df = yf.download(yf_ticker, period=f"{max(30, timeframe_days)}d", interval="1d", progress=False, threads=False)
                if (df is None or df.empty) and ticker in ["BTC", "ETH", "SOL"]:
                    fallback_usd_ticker = f"{ticker}-USD"
                    self.log_status(f"YFinance {yf_ticker} vazio. Tentando {fallback_usd_ticker}...")
                    df = yf.download(fallback_usd_ticker, period=f"{max(30, timeframe_days)}d", interval="1d", progress=False, threads=False)
                
                if df is not None and not df.empty:
                    self.log_status(f"YFinance concluído para {ticker}. Linhas: {len(df)}")
                else:
                    df = None
            except Exception as ex:
                self.log_status(f"Erro no YFinance para {ticker}: {ex}")
                df = None
                
            if df is None or df.empty:
                return {"type": "price_history", "ticker": ticker, "candles": []}

            # Processar DataFrame do YFinance
            df = df.dropna()
            if len(df) > 1500:
                df = df.tail(1500)

            candles = []
            for idx, row in df.iterrows():
                try:
                    ts = int(pd.Timestamp(idx).timestamp())
                    candles.append({
                        "time": ts,
                        "open": float(row.get("Open", 0)),
                        "high": float(row.get("High", 0)),
                        "low": float(row.get("Low", 0)),
                        "close": float(row.get("Close", 0)),
                    })
                except Exception:
                    continue

            return {"type": "price_history", "ticker": ticker, "candles": candles}
        except Exception as e:
            return {"type": "error", "message": str(e)}

    def _process_execution_result(self, ticker, price, analysis):
        parsed = parse_cio_decision(analysis or "")
        decision = parsed.action
        amount_pct = parsed.amount_pct

        current_time = time.time()
        fee_pct = 0.0003 # 0.03% taxa simulada
        spread_pct = 0.0001 # 0.01% spread
        slippage_pct = 0.0002 # 0.02% slippage
        
        is_percentage = True
        amount_value = amount_pct

        if self.account_mode == "live":
            try:
                if self._broker_live is None:
                    self._broker_live = MBBroker()
                did_trade = False
                self.live_order_timestamps = [t for t in self.live_order_timestamps if (current_time - t) <= 3600.0]
                if len(self.live_order_timestamps) >= int(settings.LIVE_MAX_ORDERS_PER_HOUR):
                    self.log_status("Limite de ordens LIVE por hora atingido. Auto Exec desativado.")
                    self.auto_execute = False

                if decision == "COMPRAR":
                    if self.auto_execute and amount_value > 0:
                        if (current_time - float(self.last_live_order_ts)) < float(settings.LIVE_ORDER_COOLDOWN_SEC):
                            self.log_status("Cooldown ativo para BUY LIVE. Aguardando.")
                        else:
                            # ══ SAFETY GATE ══ Confirma preço fresco do MB antes de executar
                            confirmed_price = self._get_live_price_internal(ticker)
                            if confirmed_price > 0:
                                price_drift_pct = abs(confirmed_price - price) / price * 100 if price > 0 else 100
                                self.log_status(f"💰 MB confirma: {ticker} = R$ {confirmed_price:,.2f} (análise usou R$ {price:,.2f} | desvio {price_drift_pct:.2f}%)")
                                safe_print({"type": "live_price", "ticker": ticker, "price": confirmed_price})
                                if price_drift_pct > 1.0:
                                    self.log_status(f"🛑 GATE: Preço derivou {price_drift_pct:.2f}% desde a análise. Ordem BUY cancelada por segurança.")
                                    decision = "AGUARDAR"
                                else:
                                    price = confirmed_price  # usa preço confirmado para calcular o custo
                                    live_p0 = self._broker_live.get_portfolio()
                                    brl = float(live_p0.get("capital_brl") or 0.0) if isinstance(live_p0, dict) else 0.0
                                    cost = brl * (amount_value / 100)
                                    cost = min(cost, float(settings.LIVE_MAX_ORDER_BRL))
                                    if cost >= float(settings.LIVE_MIN_ORDER_BRL):
                                        res = self._broker_live.place_market_order(symbol=f"{ticker}-BRL", side="buy", value_brl=cost)
                                        self.log_status(f"✅ Ordem LIVE enviada: BUY {ticker}-BRL R$ {cost:.2f} @ R$ {confirmed_price:,.2f} | resp: {str(res)[:120]}")
                                        did_trade = True
                                        self.last_live_order_ts = current_time
                                        self.live_order_timestamps.append(current_time)
                                    else:
                                        self.log_status("Saldo BRL insuficiente para BUY LIVE ou abaixo do mínimo por ordem.")
                            else:
                                self.log_status("🛑 GATE: Não foi possível confirmar o preço no MB. Ordem BUY cancelada por segurança.")
                    else:
                        self.log_status(f"Sinal LIVE: COMPRAR {amount_value}% (Auto Exec OFF)")
                elif decision == "VENDER":
                    if self.auto_execute and amount_value > 0:
                        # ══ SAFETY GATE ══ Confirma preço fresco do MB antes de executar
                        confirmed_price = self._get_live_price_internal(ticker)
                        if confirmed_price > 0:
                            price_drift_pct = abs(confirmed_price - price) / price * 100 if price > 0 else 100
                            self.log_status(f"💰 MB confirma: {ticker} = R$ {confirmed_price:,.2f} (análise usou R$ {price:,.2f} | desvio {price_drift_pct:.2f}%)")
                            safe_print({"type": "live_price", "ticker": ticker, "price": confirmed_price})
                            if price_drift_pct > 1.0:
                                self.log_status(f"🛑 GATE: Preço derivou {price_drift_pct:.2f}% desde a análise. Ordem SELL cancelada por segurança.")
                                decision = "AGUARDAR"
                            else:
                                price = confirmed_price
                                live_p0 = self._broker_live.get_portfolio()
                                assets0 = live_p0.get("assets") or {} if isinstance(live_p0, dict) else {}
                                hold = float(assets0.get(ticker) or 0.0) if isinstance(assets0, dict) else 0.0
                                qty_to_sell = hold * (amount_value / 100)
                                if qty_to_sell > 0:
                                    res = self._broker_live.place_market_order(symbol=f"{ticker}-BRL", side="sell", qty=qty_to_sell)
                                    self.log_status(f"✅ Ordem LIVE enviada: SELL {ticker}-BRL {qty_to_sell:.8f} @ R$ {confirmed_price:,.2f} | resp: {str(res)[:120]}")
                                    did_trade = True
                                    self.last_live_order_ts = current_time
                                    self.live_order_timestamps.append(current_time)
                                else:
                                    self.log_status("Sem saldo do ativo para SELL LIVE.")
                        else:
                            self.log_status("🛑 GATE: Não foi possível confirmar o preço no MB. Ordem SELL cancelada por segurança.")
                    else:
                        self.log_status(f"Sinal LIVE: VENDER {amount_value}% (Auto Exec OFF)")

                if did_trade or (current_time - self.last_live_sync) >= 15.0:
                    live_p = self._broker_live.get_portfolio()
                    if isinstance(live_p, dict) and not live_p.get("error"):
                        self.portfolio["capital"] = float(live_p.get("capital_brl") or 0.0)
                        assets = live_p.get("assets") or {}
                        self.portfolio["assets"] = {}
                        if isinstance(assets, dict):
                            for k, v in assets.items():
                                self.portfolio["assets"][k] = float(v or 0.0)
                        self.last_live_sync = current_time
            except Exception as e:
                self.log_status(f"Falha no modo LIVE: {e}")
                decision = "AGUARDAR"
                self.auto_execute = False
                self.log_status("Auto Exec desativado por segurança. Mantendo modo LIVE para monitoramento.")
        
        if decision == "COMPRAR":
            if self.portfolio['capital'] > 1.0:
                cost = self.portfolio['capital'] * (amount_value / 100)
                fee = cost * fee_pct
                final_cost = cost + fee
                
                if final_cost <= self.portfolio['capital']:
                    if self.account_mode != "live":
                        execution_price = price * (1 + spread_pct + slippage_pct)
                        qty = (cost) / execution_price
                        self.portfolio['capital'] -= final_cost
                        self.portfolio['assets'][ticker] = self.portfolio['assets'].get(ticker, 0) + qty
                        
                        self.consecutive_buys += 1
                        self.last_trade_time = current_time
                        self.log_status(f"COMPRA REALIZADA: {qty:.8f} {ticker} a R$ {execution_price:.2f}")
                else:
                    decision = "AGUARDAR"
        
        elif decision == "VENDER":
            if ticker in self.portfolio['assets'] and self.portfolio['assets'][ticker] > 0:
                if is_percentage:
                    qty_to_sell = self.portfolio['assets'][ticker] * (amount_value / 100)
                else:
                    qty_to_sell = amount_value / price
                    if qty_to_sell > self.portfolio['assets'][ticker]:
                        qty_to_sell = self.portfolio['assets'][ticker]

                if self.account_mode != "live":
                    execution_price = price * (1 - spread_pct - slippage_pct)
                    gain = qty_to_sell * execution_price
                    fee = gain * fee_pct
                    self.portfolio['capital'] += (gain - fee)
                    self.portfolio['assets'][ticker] -= qty_to_sell
                    if self.portfolio['assets'][ticker] <= 1e-10:
                        del self.portfolio['assets'][ticker]
                    
                    self.consecutive_buys = 0
                    self.last_trade_time = current_time
                    self.log_status(f"VENDA REALIZADA: {qty_to_sell:.8f} {ticker} a R$ {execution_price:.2f}")
            else:
                decision = "AGUARDAR"

        total_assets_value = 0
        for t, q in self.portfolio['assets'].items():
            asset_price = self.last_prices.get(t, price if t == ticker else 0)
            total_assets_value += q * asset_price
        
        total_value = self.portfolio['capital'] + total_assets_value
        self.history.append(total_value)
        
        return {
            "type": "step_response",
            "ticker": ticker,
            "price": price,
            "decision": decision,
            "amount_pct": int(amount_value) if decision in ("COMPRAR", "VENDER") else 0,
            "analysis": analysis,
            "portfolio": self.portfolio,
            "total_value": total_value,
            "history": self.history,
            "difficulty": self.difficulty,
        }

    def _update_market_context(self, current_ticker):
        """Atualiza indicadores globais (BTC, S&P500) e monitora baleias (Volume)."""
        now = time.time()
        if now - self.last_indicator_update < 300:
            return self.cached_indicators

        try:
            btc = yf.Ticker("BTC-USD").history(period="2d")
            sp500 = yf.Ticker("^GSPC").history(period="2d")
            
            if not btc.empty and len(btc) >= 2:
                btc_change = ((btc['Close'].iloc[-1] - btc['Close'].iloc[-2]) / btc['Close'].iloc[-2]) * 100
                self.cached_indicators["btc_change"] = btc_change
                
            if not sp500.empty and len(sp500) >= 2:
                sp500_change = ((sp500['Close'].iloc[-1] - sp500['Close'].iloc[-2]) / sp500['Close'].iloc[-2]) * 100
                self.cached_indicators["sp500_change"] = sp500_change

            yf_ticker = current_ticker
            if current_ticker in ["PETR4", "VALE3", "ITUB4", "BBDC4", "ABEV3"]: yf_ticker += ".SA"
            elif current_ticker in ["BTC", "ETH", "SOL"]: yf_ticker += "-USD"
                
            ticker_obj = yf.Ticker(yf_ticker)
            hist = ticker_obj.history(period="20d")
            if not hist.empty and len(hist) > 5:
                avg_vol = hist['Volume'].iloc[:-1].mean()
                current_vol = hist['Volume'].iloc[-1]
                if current_vol > avg_vol * 3: self.cached_indicators["whale_alert"] = "🔴 ALERTA: Baleia!"
                elif current_vol > avg_vol * 1.5: self.cached_indicators["whale_alert"] = "🟡 AVISO: Institucional"
                else: self.cached_indicators["whale_alert"] = "🟢 Normal"

            self.last_indicator_update = now
        except: pass
        return self.cached_indicators

    def reset_simulation(self, difficulty="normal", capital=100.0, target=800.0, timeframe=30):
        try:
            self.initial_capital = float(capital)
            self.target_profit = float(target)
            self.timeframe = int(timeframe)
            self.difficulty = str(difficulty).lower()
            if self.account_mode == "live":
                if self._broker_live is None:
                    self._broker_live = MBBroker()
                live_p = self._broker_live.get_portfolio()
                if isinstance(live_p, dict) and not live_p.get("error"):
                    self.portfolio = {
                        "capital": float(live_p.get("capital_brl") or 0.0),
                        "assets": dict(live_p.get("assets") or {}),
                    }
                    self.history = [self.portfolio["capital"]]
                    self.last_live_sync = time.time()
                    self.log_status(f"Ambiente resetado (LIVE): Saldo R$ {self.portfolio['capital']:.2f}")
                    return
                self.log_status("Reset LIVE: saldo indisponível, mantendo carteira atual.")
                return

            self.portfolio = {"capital": self.initial_capital, "assets": {}}
            self.last_prices = {}
            self.history = [self.initial_capital]
            self.current_step = 0
            self.monitoring = True
            self.log_status(f"Ambiente resetado: Capital R$ {self.initial_capital:.2f}")
        except: pass

    def _send_model_list(self):
        models = []
        for p in self.fixed_models:
            if os.path.exists(p):
                b = os.path.basename(p)
                if b not in models:
                    models.append(b)
        for b in list_gguf_basenames():
            if b not in models:
                models.append(b)
        safe_print({"type": "model_list", "models": models})

    def _btc_price_poll_loop(self):
        """Envia preço BTC-BRL (MB → fallback) a cada N segundos para a interface consumir via stdout."""
        time.sleep(1.0)  # deixa a UI / primeira mensagem estabilizar
        while True:
            try:
                price = self._get_live_price_internal("BTC", quiet=True)
                if price > 0:
                    self.last_prices["BTC"] = price
                    safe_print(
                        {
                            "type": "live_price",
                            "ticker": "BTC",
                            "price": price,
                            "source": "poll_10s",
                        }
                    )
                else:
                    safe_print(
                        {
                            "type": "live_price",
                            "ticker": "BTC",
                            "price": 0,
                            "error": "preço indisponível",
                            "source": "poll_10s",
                        }
                    )
            except Exception as e:
                safe_print(
                    {
                        "type": "live_price",
                        "ticker": "BTC",
                        "price": 0,
                        "error": str(e),
                        "source": "poll_10s",
                    }
                )
            time.sleep(self._btc_price_poll_interval_sec)

    def _monitor_hardware(self):
        """Monitora CPU, RAM, GPU e VRAM em tempo real para a RTX 3060."""
        while self.monitoring:
            try:
                cpu = psutil.cpu_percent()
                ram = psutil.virtual_memory().percent
                gpu_list = GPUtil.getGPUs()
                if gpu_list:
                    gpu = gpu_list[0]
                    gpu_load = gpu.load * 100
                    vram_used = gpu.memoryUsed
                    vram_total = gpu.memoryTotal
                    vram_percent = (vram_used / vram_total) * 100
                    
                    safe_print({
                        "type": "system_stats", 
                        "cpu": cpu, 
                        "ram": ram,
                        "gpu": gpu_load,
                        "vram": vram_percent,
                        "vram_mb": vram_used
                    })
                else:
                    safe_print({"type": "system_stats", "cpu": cpu, "ram": ram, "gpu": 0, "vram": 0})
                
                time.sleep(1.5) # Frequência ligeiramente maior para monitorar picos
            except: 
                time.sleep(5)

    def log_status(self, message):
        safe_print({"type": "status_log", "message": message})

# --- LOOP PRINCIPAL ---
if __name__ == "__main__":
    try:
        bridge = Bridge()
        logger.info("Bridge instanciada com sucesso.")
    except Exception as e:
        logger.error(f"FALHA CRÍTICA NA INSTANCIAÇÃO DA BRIDGE: {e}")
        print(json.dumps({"type": "error", "message": f"Falha ao iniciar Bridge: {e}"}))
        sys.stdout.flush()
        sys.exit(1)
    
    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                break
            
            # Limpeza de caracteres não-JSON
            line = line.strip()
            if not line.startswith('{'):
                match = re.search(r'(\{.*\})', line)
                if match:
                    line = match.group(1)
            
            data = json.loads(line)
            cmd = data.get("cmd")
            
            if cmd == "list_models":
                bridge._send_model_list()
            
            elif cmd == "get_price":
                # Consulta preço real sob demanda (independente da Tríade)
                ticker_p = str(data.get("ticker", "BTC")).strip().upper()
                def _price_worker():
                    try:
                        price = bridge._get_live_price_internal(ticker_p)
                        safe_print({"type": "live_price", "ticker": ticker_p, "price": price})
                    except Exception as e:
                        safe_print({"type": "live_price", "ticker": ticker_p, "price": 0, "error": str(e)})
                threading.Thread(target=_price_worker, daemon=True).start()
            
            elif cmd == "step":
                # Busca e emite o preço ANTES de iniciar a Tríade (garante exibição na UI)
                ticker_s = data.get("ticker", "PETR4")
                def _pre_price_worker():
                    try:
                        price = bridge._get_live_price_internal(ticker_s)
                        if price > 0:
                            safe_print({"type": "live_price", "ticker": ticker_s, "price": price})
                    except Exception:
                        pass
                threading.Thread(target=_pre_price_worker, daemon=True).start()

                res = bridge.run_step(
                    ticker=ticker_s,
                    model_name=data.get("model"),
                    analyst_enabled=data.get("analyst_enabled", True),
                    history_hours=int(data.get("history_hours", 48)),
                    forecast_hours=int(data.get("forecast_hours", 2))
                )
                safe_print(res)
            
            elif cmd == "reset":
                bridge.reset_simulation(
                    difficulty=data.get("difficulty", "normal"),
                    capital=data.get("capital", 100.0),
                    target=data.get("target", 800.0),
                    timeframe=data.get("timeframe", 30)
                )
                safe_print({"type": "status_log", "message": "Simulação resetada."})
            
            elif cmd == "history":
                ticker = data.get("ticker", "BTC")
                timeframe_days = int(data.get("timeframe", 30))
                safe_print({"type": "status_log", "message": f"Carregando histórico: {ticker}..."})

                def _history_worker():
                    try:
                        res = bridge.get_price_history(
                            ticker=ticker,
                            timeframe_days=timeframe_days,
                        )
                        safe_print(res)
                    except Exception as e:
                        safe_print({"type": "error", "message": str(e)})

                threading.Thread(target=_history_worker, daemon=True).start()
            
            elif cmd == "mb_auth_test":
                try:
                    from src.integrations.mb_oauth import get_oauth_client_from_env
                    oauth = get_oauth_client_from_env()
                    oauth.get_access_token()
                    safe_print({"type": "mb_auth_test", "authorized": True})
                except Exception as e:
                    safe_print({"type": "mb_auth_test", "authorized": False, "error": str(e)})
            
            elif cmd == "mb_fees":
                asset = str(data.get("asset", "BTC")).strip().upper()
                if asset not in ["BTC", "ETH", "SOL"]:
                    safe_print({"type": "mb_fees", "asset": asset, "error": "Ativo não suportado"})
                else:
                    try:
                        res = bridge._mb_public_get(f"/{asset}/fees")
                        safe_print({"type": "mb_fees", "asset": asset, "data": res})
                    except Exception as e:
                        safe_print({"type": "mb_fees", "asset": asset, "error": str(e)})
            
            elif cmd == "set_account_mode":
                mode = str(data.get("mode", "demo")).strip().lower()
                if mode not in ["demo", "live"]:
                    safe_print({"type": "status_log", "message": f"Modo inválido: {mode}"})
                else:
                    bridge.account_mode = mode
                    bridge.auto_execute = False
                    safe_print({"type": "status_log", "message": "Auto Exec: OFF"})
                    if mode == "live" and bridge._broker_live is None:
                        try:
                            bridge._broker_live = MBBroker()
                        except Exception as e:
                            bridge.account_mode = "demo"
                            safe_print({"type": "status_log", "message": f"Falha ao ativar modo LIVE: {e}. Mantendo DEMO."})
                            continue
                    if mode == "live":
                        try:
                            live_p = bridge._broker_live.get_portfolio() if bridge._broker_live is not None else {}
                            if isinstance(live_p, dict) and not live_p.get("error"):
                                bridge.portfolio["capital"] = float(live_p.get("capital_brl") or 0.0)
                                bridge.portfolio["assets"] = {}
                                assets = live_p.get("assets") or {}
                                if isinstance(assets, dict):
                                    for k, v in assets.items():
                                        bridge.portfolio["assets"][k] = float(v or 0.0)
                                bridge.history = [bridge.portfolio["capital"]]
                                bridge.last_live_sync = time.time()
                        except Exception as e:
                            safe_print({"type": "status_log", "message": f"Saldo LIVE indisponível no momento: {e}"})
                    safe_print({"type": "status_log", "message": f"Modo de conta: {bridge.account_mode.upper()}."})
            
            elif cmd == "set_auto_exec":
                bridge.auto_execute = bool(data.get("enabled", False))
                safe_print({"type": "status_log", "message": f"Auto Exec: {'ON' if bridge.auto_execute else 'OFF'}"})
            
            elif cmd == "account_balance":
                if bridge.account_mode == "live":
                    if bridge._broker_live is None:
                        bridge._broker_live = MBBroker()
                    res = bridge._broker_live.get_portfolio()
                    safe_print({"type": "account_balance", "mode": "live", "data": res})
                else:
                    res = bridge._broker_demo.get_portfolio()
                    safe_print({"type": "account_balance", "mode": "demo", "data": res})
                
            elif cmd == "chat":
                bridge.user_guidance = data.get("message", "")
                safe_print({"type": "status_log", "message": "Instrução recebida pela IA."})
                
        except Exception as e:
            safe_print({"type": "error", "message": str(e)})
