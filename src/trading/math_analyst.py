import os
import json
from pathlib import Path

import pandas as pd
from loguru import logger
from src.utils.llm_loader import LLMLoader
from src.trading.technical_analysis import TechnicalAnalysis
import yfinance as yf
from src.utils.config import settings
from src.trading.prompt_grounding import build_math_grounding

# Raiz do projeto (src/trading → parents[2]) para CSV em data/ não depender do cwd
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _PROJECT_ROOT / "data"


class MathAnalystAgent:
    """
    Analista Matemático de Precisão (Qwen 14B).
    Foca em cálculos técnicos, indicadores e estrutura de preço puras.
    """
    def __init__(self, model_path: str = None, loader: LLMLoader = None):
        self.llm_loader = loader if loader is not None else LLMLoader(model_path, n_ctx=settings.N_CTX)

    def calculate_technical_setup(self, ticker: str, history_hours: int = 48) -> dict:
        logger.info(f"MathAnalyst: Realizando cálculos técnicos e estatísticos de precisão para {ticker}...")
        
        # 1. Obter dados e calcular indicadores
        # Ajuste inteligente de ticker para Yahoo Finance
        if ticker in ["BTC", "ETH", "SOL"]:
            yf_ticker = ticker + "-USD" # Padroniza para USD no Yahoo (mais estável)
        elif "-" in ticker or "." in ticker:
            yf_ticker = ticker # Já está formatado
        else:
            yf_ticker = ticker + ".SA" # Padrão B3
            
        start_time = __import__('time').time()
        df = yf.Ticker(yf_ticker).history(period=f"{(history_hours // 24) + 2}d", interval="1h")
        # Fallback rápido se o yfinance demorar demais ou vier vazio
        if df is None or df.empty or (__import__('time').time() - start_time) > 8:
            try:
                csv_fallback = _DATA_DIR / f"{ticker}.csv"
                df = pd.read_csv(csv_fallback).tail(max(48, history_hours))
            except Exception:
                df = pd.DataFrame(columns=['Open', 'High', 'Low', 'Close', 'Volume'])

        _DATA_DIR.mkdir(parents=True, exist_ok=True)
        temp_path = str(_DATA_DIR / f"temp_math_{ticker}.csv")
        df.to_csv(temp_path)
        
        ta = TechnicalAnalysis(temp_path)
        df_indicators = ta.calculate_indicators()
        stats = df_indicators.tail(24).to_dict(orient='records')  # 24h de contexto matemático

        if not stats:
            logger.warning(f"MathAnalyst: sem snapshot técnico (série vazia ou indicadores indisponíveis) para {ticker}.")
            last_snapshot = {
                "aviso": "dados_insuficientes_para_indicadores",
                "ticker": ticker,
                "bars_indicators_df": int(len(df_indicators)),
            }
        else:
            last_snapshot = stats[-1]

        last_bar_time = None
        try:
            if df is not None and not df.empty:
                last_bar_time = pd.Timestamp(df.index[-1]).isoformat()
        except Exception:
            last_bar_time = None
        n_bars = int(len(df)) if df is not None else 0
        grounding = build_math_grounding(ticker, yf_ticker, n_bars, last_bar_time)

        prompt = f"""<|start_header_id|>system<|end_header_id|>
{grounding}
Você é o Estrategista Quantitativo e Analista de Precisão do TGR-01 Elite V19 (Modelo Qwen 14B).
Sua missão é a frieza estatística: identificar confluências matemáticas e estruturas de preço SMC.

[DADOS TÉCNICOS (Snapshot)]:
{json.dumps(last_snapshot, indent=2)}

[DIRETRIZES DE CÁLCULO]:
1. **SMC (Smart Money Concepts)**: Identifique Order Blocks (OB), MSB (Market Structure Break) e FVG (Fair Value Gap).
2. **VWAP e Liquidez**: Onde está a maior concentração de volume? O preço está sendo atraído pelo VWAP ou rejeitado?
3. **Momentum Quant**: Combine RSI, Aroon e Médias Móveis para definir o "Momentum Score".
4. **Precisão**: Calcule níveis exatos de Stop Loss (SL) e Take Profit (TP) baseados no ATR.

[REQUISITOS]:
- Pense passo a passo: Analise a tendência macro -> Identifique a estrutura -> Calcule as zonas de liquidez.
- Use a tag <think> para seu raciocínio e </think> para fechar.
- A PONTUAÇÃO_TÉCNICA deve ser um valor de 0 a 100 baseado na força da confluência matemática.
- Os números OHLC/RSI/ATR devem derivar apenas do snapshot [DADOS TÉCNICOS]. Se a série estiver vazia, declare "dados insuficientes" em vez de inventar cotações.

[FORMATO DE RESPOSTA OBRIGATÓRIO]:
<think>
(Cálculos e raciocínio técnico em Português Brasileiro)
</think>
PONTUAÇÃO_TÉCNICA: (0-100)
ZONAS_CHAVE: (Zonas de Entrada, SL e TP em R$)
ANÁLISE_MATEMÁTICA: (Resumo dos indicadores e viés técnico)
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""

        result = self.llm_loader.generate(prompt, temperature=0.1) # Temperatura baixa para máxima precisão matemática
        answer = result.get("answer", "")
        
        # Extração simples de pontuação técnica
        score = 50
        try:
            import re
            match = re.search(r"PONTUAÇÃO_TÉCNICA:\s*(\d+)", answer)
            if match: score = int(match.group(1))
        except: pass

        return {
            "technical_score": score,
            "math_summary": answer,
            "last_stats": last_snapshot,
        }
