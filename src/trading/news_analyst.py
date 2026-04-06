
import os
import json
import datetime
from loguru import logger
from src.utils.llm_loader import LLMLoader
from src.utils.news_scraper import get_elite_news

from src.utils.config import settings
from src.trading.prompt_grounding import build_news_grounding

class NewsAnalystAgent:
    """
    Analista de Notícias e Lógica (DeepSeek-R1 14B).
    Foca em extrair o sentimento real e impacto macro das notícias usando CoT.
    """
    def __init__(self, model_path: str = None, loader: LLMLoader = None):
        self.llm_loader = loader if loader is not None else LLMLoader(model_path, n_ctx=settings.N_CTX)

    def analyze_news(self, ticker: str) -> dict:
        logger.info(f"NewsAnalyst: Validando notícias e lógica macro para {ticker}...")
        
        # 1. Coletar notícias
        news_data = get_elite_news() or []
        top_news = news_data[:5]
        news_str = "\n".join(top_news) if top_news else "Sem notícias recentes."

        grounding = build_news_grounding(ticker, top_news)

        prompt = f"""<|start_header_id|>system<|end_header_id|>
{grounding}
Você é o Analista Sênior de Inteligência Macro e Sentimento do TGR-01 Elite V19.
Sua especialidade é decifrar o fluxo de informações do mercado brasileiro (B3) e global (Cripto/Forex) para identificar o "Smart Money".

[NOTÍCIAS COLETADAS]:
{news_str}

[DIRETRIZES DE ANÁLISE]:
1. **Diferenciação**: Separe o ruído midiático (Varejo) da intenção Institucional (Baleias).
2. **Contexto Macro**: Avalie o impacto de decisões do COPOM, FED, e indicadores como IPCA/Payroll no {ticker}.
3. **Sentimento On-chain/Fluxo**: Se {ticker} for cripto, considere taxas de financiamento e saídas de corretoras.
4. **Verificação**: Questione se a notícia é um "Bull Trap" ou "Bear Trap".

[REQUISITOS]:
- Use seu pensamento profundo (<think>) para um raciocínio dialético: apresente a tese, a antítese e chegue à síntese macro.
- O SENTIMENTO deve ser um reflexo da força do movimento esperado (-10 para pânico/crash, +10 para euforia/moon).
- Baseie-se apenas nas manchetes listadas em [NOTÍCIAS COLETADAS]. Se não houver linhas, não invente fontes nem datas.

[FORMATO DE RESPOSTA OBRIGATÓRIO]:
<think>
(Raciocínio profundo em Português Brasileiro)
</think>
SENTIMENTO: (Número de -10 a +10)
RESUMO_MACRO: (Análise executiva para o CIO)
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""

        result = self.llm_loader.generate(prompt, temperature=0.3)
        answer = result.get("answer", "")
        
        # Extração simples de sentimento
        sentiment = 0
        try:
            import re
            match = re.search(r"SENTIMENTO:\s*(-?\d+)", answer)
            if match: sentiment = int(match.group(1))
        except: pass

        return {
            "sentiment_score": sentiment,
            "macro_summary": answer,
            "raw_news": news_str
        }
