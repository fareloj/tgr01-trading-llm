import os
import pandas as pd
from loguru import logger
from src.trading.technical_analysis import TechnicalAnalysis
from src.utils.llm_loader import LLMLoader
from src.utils.news_scraper import get_elite_news
from ddgs import DDGS
import json
import datetime
import yfinance as yf

class AnalystAgent:
    """
    IA Analista (Leve) responsável por processar 40+ indicadores e notícias.
    Seu objetivo é filtrar os melhores horários e criar um relatório para o DeepSeek-R1.
    Analisa o gráfico de 48 horas antes de dar a previsão.
    """
    
    def __init__(self, model_path: str):
        self.llm_loader = LLMLoader(model_path, n_ctx=8192) # Contexto aumentado para 8192
        self.current_window = None

    def analyze_market_readiness(self, ticker: str, data_path: str, history_hours: int = 48, forecast_hours: int = 2) -> dict:
        """
        Analisa se o mercado está propício para operação baseado nos últimos dados e no gráfico de history_hours.
        """
        logger.info(f"AnalystAgent: Iniciando análise profunda de {history_hours}h para {ticker}...")
        
        # 1. Buscar dados recentes para Indicadores e Tendência (Folga de 2 dias a mais que o solicitado)
        try:
            yf_ticker = ticker + "-BRL" if ticker in ["BTC", "ETH", "SOL"] else ticker + ".SA"
            t = yf.Ticker(yf_ticker)
            # Pegamos history_hours + 48h para ter indicadores estáveis (SMA200 etc)
            period_days = (history_hours // 24) + 3
            df_recent = t.history(period=f"{period_days}d", interval="1h")
            
            if df_recent.empty:
                logger.warning(f"AnalystAgent: Dados Yahoo Finance vazios. Usando CSV como fallback.")
                df_recent = pd.read_csv(data_path).tail(200)
        except Exception as e:
            logger.error(f"AnalystAgent: Erro ao buscar dados reais: {e}")
            df_recent = pd.read_csv(data_path).tail(200)

        # 2. Resumo de Histórico Customizado
        history_summary = self._summarize_history(df_recent, ticker, hours=history_hours)
        
        # 3. Calcular 40+ Indicadores
        temp_path = os.path.join("data", "temp_analyst_data.csv")
        os.makedirs("data", exist_ok=True)
        df_recent.to_csv(temp_path)
        
        ta = TechnicalAnalysis(temp_path)
        df_indicators = ta.calculate_indicators()
        recent_stats = df_indicators.tail(10).to_dict(orient='records')
        
        # 4. Buscar Notícias
        news = self._get_latest_news(ticker)
        
        # 5. Prompt para a IA Leve com contexto customizado
        prompt = self._build_analyst_prompt(ticker, recent_stats, news, history_summary, forecast_hours)
        
        logger.info(f"AnalystAgent: Gerando relatório estratégico (Previsão: {forecast_hours}h)...")
        result = self.llm_loader.generate(prompt, temperature=0.3)
        
        analysis_text = result.get("answer", result.get("think", ""))
        
        # 6. Extrair Janela de Operação (Prioriza o que a IA disser, senão usa forecast_hours)
        window_minutes = forecast_hours * 60 
        if "JANELA:" in analysis_text:
            try:
                import re
                match = re.search(r"JANELA:\s*(\d+)", analysis_text)
                if match:
                    window_minutes = int(match.group(1))
            except: pass

        report = {
            "ticker": ticker,
            "timestamp": datetime.datetime.now().isoformat(),
            "window_minutes": window_minutes,
            "summary": analysis_text,
            "history_summary": history_summary,
            "technical_summary": "40+ Indicadores processados",
            "news_summary": news[:500] + "..." if len(news) > 500 else news
        }
        
        report_path = os.path.join("data", "reports", f"analyst_report_{ticker}.json")
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=4)
            
        return report

    def _summarize_history(self, df: pd.DataFrame, ticker: str, hours: int = 48) -> dict:
        """Realiza uma leitura técnica profunda do período solicitado."""
        try:
            # Pegamos exatamente as últimas X horas (candles de 1h)
            df_slice = df.tail(hours).copy()
            
            if len(df_slice) < 2:
                return {"summary": "Dados insuficientes para o período solicitado.", "tendency": "Indefinida"}

            start_price = df_slice.iloc[0]['Open']
            end_price = df_slice.iloc[-1]['Close']
            high_val = df_slice['High'].max()
            low_val = df_slice['Low'].min()
            change_pct = ((end_price - start_price) / start_price) * 100
            
            tendency = "Alta" if change_pct > 0.5 else ("Baixa" if change_pct < -0.5 else "Lateral")
            
            avg_vol = df_slice['Volume'].mean()
            last_vol = df_slice.iloc[-1]['Volume']
            vol_status = "Alto" if last_vol > avg_vol * 1.5 else ("Baixo" if last_vol < avg_vol * 0.5 else "Normal")

            summary_text = (
                f"--- LEITURA GRÁFICA {hours} HORAS ({ticker}) ---\n"
                f"- TENDÊNCIA PERÍODO: {tendency} ({change_pct:.2f}%)\n"
                f"- RANGE: R$ {low_val:.2f} a R$ {high_val:.2f}\n"
                f"- MÁXIMA/MÍNIMA: R$ {high_val:.2f} / R$ {low_val:.2f}\n"
                f"- VOLUME MÉDIO: {avg_vol:.0f} ({vol_status})\n"
                f"- MOVIMENTO: R$ {start_price:.2f} -> R$ {end_price:.2f}"
            )

            return {
                "summary": summary_text,
                "tendency": tendency,
                "change_pct": change_pct,
                "high": high_val,
                "low": low_val,
                "hours": hours
            }
        except Exception as e:
            logger.error(f"Erro ao resumir histórico: {e}")
            return {"summary": f"Erro ao processar histórico de {hours}h.", "tendency": "Indefinida"}

    def _get_latest_news(self, ticker: str) -> str:
        try:
            elite = get_elite_news()
            with DDGS() as ddgs:
                web = list(ddgs.news(f"{ticker} price action", max_results=3))
            
            news_str = "NOTÍCIAS ELITE:\n" + "\n".join(elite[:3])
            news_str += "\nNOTÍCIAS WEB:\n" + "\n".join([f"- {n['title']}" for n in web])
            return news_str
        except:
            return "Sem notícias disponíveis."

    def _build_analyst_prompt(self, ticker, stats, news, history_summary, forecast_hours) -> str:
        last_price = stats[-1]['Close']
        rsi = stats[-1]['RSI']
        fvg = "Detectado" if stats[-1].get('FVG_Up') or stats[-1].get('FVG_Down') else "Não detectado"
        
        return f"""<|start_header_id|>system<|end_header_id|>
Você é o Analista Estratégico Sênior do TGR-01 (Modelo 14B). Sua missão é realizar uma análise técnica profunda do {ticker} focando no histórico de {history_summary.get('hours', 48)} HORAS.

[HISTÓRICO TÉCNICO ({history_summary.get('hours', 48)} HORAS)]:
{history_summary['summary']}

[ESTADO ATUAL DO MERCADO]:
- Preço Atual: R$ {last_price:.2f}
- RSI: {rsi:.2f}
- SMC (Smart Money Concepts): {fvg}
- VWAP Dist: {stats[-1].get('Dist_VWAP', 0):.2f}%
- Estrutura (MSB): {'Quebra de Alta' if stats[-1].get('MSB_Bull') else 'Consolidado'}

[NOTÍCIAS]:
{news}

[INSTRUÇÕES - USE SEU PENSAMENTO PROFUNDO]:
1. Use o bloco <think> para analisar se o movimento de {history_summary.get('hours', 48)}h é uma acumulação ou distribuição.
2. Defina a JANELA ideal (em minutos) para o Executor operar.
3. Gere o relatório final para o Executor.

[FORMATO DE RESPOSTA]:
<think>
(Sua análise profunda aqui)
</think>
ANÁLISE: (seu resumo técnico institucional)
JANELA: (número de minutos)
<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""

if __name__ == "__main__":
    # Teste rápido
    analyst = AnalystAgent(r"d:\IA\models\trained_models\DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf")
    # analyst.analyze_market_readiness("BTC", "data/BTC_2020-01-01_to_2026-03-18.csv")
