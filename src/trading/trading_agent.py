import pandas as pd
import os
import requests
import re
from typing import List, Dict
from loguru import logger
from src.utils.llm_loader import LLMLoader
from src.rag.rag_engine import RAGManager
from src.utils.news_scraper import get_elite_news
from ddgs import DDGS

from src.trading.technical_analysis import TechnicalAnalysis

class TradingAgent:
    """
    Agente de Trading Inteligente que utiliza Llama 3 para analisar dados 
    e sugerir estratégias de investimento.
    """
    
    def __init__(self, model_path: str, rag_persist_dir: str = "data/vectorstore"):
        self.llm_loader = LLMLoader(model_path)
        self.rag_manager = RAGManager(persist_directory=rag_persist_dir)
        self.model = None

    def _get_crypto_sentiment(self) -> str:
        """Busca o Fear & Greed Index e dados on-chain simplificados."""
        try:
            # 1. Fear & Greed Index
            fg_res = requests.get("https://api.alternative.me/fng/", timeout=5)
            fg_data = fg_res.json()['data'][0]
            sentiment = f"Fear & Greed Index: {fg_data['value']} ({fg_data['value_classification']})"
            
            return sentiment
        except:
            return "Sentimento: Neutro (Dados indisponíveis)"

    def _prepare_data_context(self, ticker: str, data_path: str) -> str:
        """Lê os dados históricos, calcula indicadores e cria um resumo textual."""
        if not os.path.exists(data_path):
            logger.error(f"Arquivo de dados não encontrado: {data_path}")
            return ""
        
        try:
            ta = TechnicalAnalysis(data_path)
            df = ta.calculate_indicators()
            # Pegamos as últimas 3 linhas com indicadores chave
            recent = df.tail(3)[['Date', 'Close', 'RSI', 'SMA_20', 'SMA_50', 'MACD']].to_string(index=False)
            return recent
        except Exception as e:
            logger.warning(f"Erro ao calcular indicadores: {e}. Usando dados brutos.")
            df = pd.read_csv(data_path)
            return df.tail(5).to_string(index=False)

    def _get_crypto_news(self, ticker: str) -> str:
        """Busca notícias frescas de fontes especializadas em Cripto (Coindesk, Cointelegraph)."""
        try:
            # 1. Busca direta via Scraping (Mais Elite)
            elite_headlines = get_elite_news()
            
            # 2. Busca complementar via DuckDuckGo com foco em notícias de hoje
            with DDGS() as ddgs:
                import datetime
                now_str = datetime.datetime.now().strftime('%H:%M')
                
                news_items = []
                for h in elite_headlines:
                    news_items.append(f"[{now_str}][ELITE] {h}")
                
                # Busca primária via DDGS
                results = list(ddgs.news(f"{ticker} latest", region="wt-wt", max_results=3))
                for r in results:
                    news_items.append(f"[{now_str}][DDGS] {r['title']}: {r.get('body','')[:200]}...")
                
                if not news_items:
                    # Fallback: Busca geral se não houver notícias específicas de hoje
                    query_fallback = f"{ticker} latest market news"
                    results_fb = list(ddgs.news(query_fallback, region="wt-wt", max_results=3))
                    for r in results_fb:
                        news_items.append(f"[{now_str}][LATEST] {r['title']}: {r['body'][:200]}...")

                return "\n".join(news_items) if news_items else "Sem notícias de elite no momento."
        except Exception as e:
            logger.warning(f"Erro ao buscar notícias de elite: {e}")
            return "Erro na busca de notícias."

    def _get_historical_context(self, ticker: str) -> str:
        """Busca marcos históricos de preço para dar perspectiva à IA."""
        # Base de conhecimento estática sobre o passado do BTC (Halvings, ATHs)
        history_map = {
            "BTC": (
                "- ATH Histórica: R$ 510.000 (Março 2024)\n"
                "- Ciclo de Halving: Próximo em Abril 2024 (Redução de oferta)\n"
                "- Padrão 2021: Topo duplo em US$ 64k e US$ 69k."
            ),
            "ETH": (
                "- ATH Histórica: US$ 4.800 (Nov 2021)\n"
                "- The Merge: Mudança para PoS em Set 2022."
            )
        }
        return history_map.get(ticker, "Dados históricos básicos de mercado.")

    def analyze_asset(self, ticker: str, data_file: str, portfolio_context: str = "", analyst_report: str = "", query: str = "Devo comprar ou vender?") -> str:
        """
        Análise 360: Dados Técnicos + RAG de Elite + Sentimento On-chain + Relatório do Analista.
        """
        import datetime
        import json
        now = datetime.datetime.now()
        current_time_str = now.strftime("%d/%m/%Y %H:%M:%S")
        
        logger.info(f"Iniciando análise 360 para: {ticker} em {current_time_str}")
        
        # 1. Dados Técnicos e Sentimento
        tech_context = self._prepare_data_context(ticker, data_file)
        crypto_sentiment = self._get_crypto_sentiment() if ticker in ["BTC", "ETH", "SOL"] else ""
        
        # 2. RAG e Notícias de Elite (Injetando Tempo Real na Busca)
        elite_news = self._get_crypto_news(f"{ticker} price news {now.strftime('%B %Y')}")
        historical_facts = self._get_historical_context(ticker)
        
        try:
            category = "crypto" if ticker in ["BTC", "ETH", "SOL"] else "stock"
            kb_docs = self.rag_manager.search(f"análise de {ticker}", k=3, ticker=ticker, category=category)
            kb_context = "\n".join([f"[{doc.metadata.get('date_str', 'N/A')}] {doc.page_content}" for doc in kb_docs])
            
            rag_context = (
                f"--- NOTÍCIAS DE ELITE (COINDESK/COINTELEGRAPH) ---\n{elite_news}\n\n"
                f"--- MARCOS HISTÓRICOS DE {ticker} ---\n{historical_facts}\n\n"
                f"--- RELATÓRIOS INTERNOS (RAG) ---\n{kb_context}\n\n"
                f"--- FILTRAGEM DO ANALISTA LITE ---\n{analyst_report if analyst_report else 'Nenhuma filtragem prévia.'}"
            )
        except Exception as e:
            logger.warning(f"Erro no RAG: {e}")
            rag_context = "Contexto externo limitado."
        
        # 3. Extração de segurança do saldo atual e indicadores do portfolio_context
        try:
            # Extração de Saldo BRL
            balance_match = re.search(r"SALDO DISPONÍVEL EM DINHEIRO:\s*R\$\s*([\d\.,]+)", portfolio_context)
            if balance_match:
                balance_str = balance_match.group(1)
                if ',' in balance_str and '.' in balance_str:
                    clean_balance = balance_str.replace('.', '').replace(',', '.')
                elif ',' in balance_str:
                    clean_balance = balance_str.replace(',', '.')
                else:
                    clean_balance = balance_str
                current_balance = float(clean_balance)
            else:
                current_balance = 0
            
            # Extração de USDT/Tether (Stablecoin para liquidez)
            usdt_match = re.search(r"'(?:USDT|TETHER)':\s*([\d\.]+)", portfolio_context)
            usdt_balance = float(usdt_match.group(1)) if usdt_match else 0
            
            whale_match = re.search(r"WHALE TRACKER \(BALEIAS\):\s*(.+)", portfolio_context)
            whale_status = whale_match.group(1).strip() if whale_match else "Normal"
        except Exception as e:
            logger.warning(f"Erro ao extrair saldo: {e}")
            current_balance = 0
            usdt_balance = 0
            whale_status = "Normal"

        # Prompt Elite V18 - Otimização Máxima com Chain of Verification (CoVe)
        prompt = f"""<|start_header_id|>system<|end_header_id|>
Você é o TGR-01, o Trader de Elite definitivo (Versão Elite-V18 Fine-tuned).
Sua missão é operar como um Fundo de Hedge Institucional, focando em Smart Money Concepts (SMC) e Wyckoff.

[REGRAS DE OURO DO DANIEL]:
1. "Não siga o gráfico, siga quem tem o dinheiro para desenhá-lo."
2. Leading Indicators: BTC e S&P500 são os termômetros do mundo. Se ambos caem, proteja o capital imediatamente.
3. Whale Tracking: Identificar "paredes de compra" (buy walls) no Order Book para ver onde a baleia defende o preço.
4. Volume Abnormal: Volume subindo 5x com preço parado indica ACUMULAÇÃO silenciosa de baleias.
5. Auto-Ajuste: Usar Critério de Kelly para nunca arriscar mais do que a confiança permite.

[DIRETRIZES DE OPERAÇÃO - LEI ABSOLUTA]:
1. !!! ALERTA DE INSOLVÊNCIA !!!: Se SALDO REAL EM CAIXA for menor que R$ 1,00, você está TERMINANTEMENTE PROIBIDO de sugerir COMPRAR novos ativos. Sua única opção é "AGUARDAR" ou "VENDER". 
2. SMC & FLUXO: Identifique Liquidity Sweeps, Order Blocks (OB), Fair Value Gaps (FVG) e Market Structure Breaks (MSB).
3. WHALE TRACKER: Monitore fluxos institucionais. Grandes fluxos para exchanges = Venda iminente.
4. WYCKOFF: Identifique fases de Acumulação, Markup, Distribuição e Markdown.

[CONTEXTO DE MERCADO]:
- Ativo: {ticker}
- SALDO REAL EM CAIXA: R$ {current_balance:.2f} (ATENÇÃO: {"SALDO CRÍTICO" if current_balance < 1 and usdt_balance == 0 else "SALDO OK"})
- LIQUIDEZ USDT: {usdt_balance:.2f} USDT
- WHALE STATUS: {whale_status}
- SENTIMENTO: {crypto_sentiment}

[DADOS TÉCNICOS & INDICADORES (SMC REFINADO)]:
{tech_context}

[INTELIGÊNCIA RAG & NOTÍCIAS]:
{rag_context}

[ESTRUTURA DE RESPOSTA OBRIGATÓRIA - NÃO PULE NENHUMA SEÇÃO]:
<think>
[COMANDO]: Resuma os comandos aceitos (COMPRAR X%, VENDER X%, AGUARDAR).
[CONTEXTO ATUAL]: Ativo, Saldo e Liquidez.
[DADOS TÉCNICOS]: Repita os indicadores SMC (VWAP, Divergências, FVG).
[CHAIN OF VERIFICATION (CoVe)]:
   - 3 Motivos para COMPRAR (Baseado em SMC/Wyckoff).
   - 3 Motivos para NÃO COMPRAR (Fatores de risco/Divergências).
   - Veredito da Verificação: Os motivos de compra invalidam os de risco?
[ANÁLISE SMC/WYCKOFF]: Identificação de manipulação institucional e estrutura de 48h.
[KELLY CRITERION]: Cálculo matemático para dimensionamento.
[ESTRATÉGIA]: Stop Loss (máx 2%), Alvo e Plano de Ação.
</think>
[CONCLUSÃO] DECISÃO % (Ex: COMPRAR 50%, VENDER 100%, AGUARDAR)"""
        
        try:
            # Injeção ultra-forçada V18 com CoVe
            full_prompt = (
                prompt + 
                " <|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
                "<think>\n"
                f"[COMANDO]: COMPRAR X%, VENDER X%, AGUARDAR.\n"
                f"[CONTEXTO ATUAL]: Ativo: {ticker} | SALDO REAL: R$ {current_balance:.2f} | LIQUIDEZ USDT: {usdt_balance:.2f}\n"
                f"[DADOS TÉCNICOS]:"
            )
            result = self.llm_loader.generate(full_prompt, max_tokens=2048, temperature=0.5)
            
            think = result.get("think", "")
            answer = result.get("answer", "")
            
            # Reconstrução Elite para a Interface
            final_think = (
                f"[COMANDO]: COMPRAR X%, VENDER X%, AGUARDAR.\n"
                f"[CONTEXTO ATUAL]: Ativo: {ticker} | SALDO REAL: R$ {current_balance:.2f} | LIQUIDEZ USDT: {usdt_balance:.2f}\n"
                f"[DADOS TÉCNICOS]: {think}"
            )
            
            if "[CONCLUSÃO]" in final_think:
                parts = final_think.split("[CONCLUSÃO]", 1)
                final_think = parts[0]
                if not answer:
                    answer = "[CONCLUSÃO] " + parts[1]
            
            return f"<think>\n{final_think.strip()}\n</think>\n{answer.strip()}"
        except Exception as e:
            logger.error(f"Erro na geração Elite V18: {e}")
            return "Erro ao processar análise institucional."

if __name__ == "__main__":
    # Exemplo de uso com DeepSeek-R1
    MODEL_PATH = r"d:\IA\models\trained_models\DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf"
    agent = TradingAgent(MODEL_PATH)
    
    # Exemplo de análise para PETR4 (usando o arquivo que baixamos)
    # ticker = "PETR4"
    # data_file = r"data\PETR4_2020-01-01_to_2026-03-18.csv"
    # result = agent.analyze_asset(ticker, data_file)
    # print(f"--- ANÁLISE DO AGENTE ---\n{result}")
