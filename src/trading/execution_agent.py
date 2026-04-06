from typing import Any, Dict, Optional

from loguru import logger

from src.trading.prompt_grounding import build_cio_ground_truth
from src.utils.config import settings
from src.utils.llm_loader import LLMLoader


class ExecutionAgent:
    """
    Agente de Execução Final (DeepSeek-R1 14B).
    Consolida as notícias (Notícias) + matemática (Matemática) e decide o trade final.
    """
    def __init__(self, model_path: str = None, loader: LLMLoader = None):
        self.llm_loader = loader if loader is not None else LLMLoader(model_path, n_ctx=settings.N_CTX)

    def decide_final_trade(
        self,
        ticker: str,
        news_report: dict,
        math_report: dict,
        portfolio_context: str,
        *,
        reference_price: Optional[float] = None,
        market_stats: Optional[Dict[str, Any]] = None,
    ) -> str:
        logger.info(f"ExecutionAgent: Consolidando todos os dados de 14B para decisão final em {ticker}...")

        ground = build_cio_ground_truth(
            ticker=ticker,
            portfolio_context=portfolio_context,
            news_report=news_report,
            math_report=math_report,
            reference_price=reference_price,
            market_stats=market_stats,
        )

        prompt = f"""<|start_header_id|>system<|end_header_id|>
{ground}
Você é o Diretor de Investimentos (CIO) do TGR-01 Elite V19.
Sua missão é dar a ordem final de execução após confrontar a inteligência macro e técnica de seus analistas (Triade IA).

[ANÁLISE MACRO ({news_report.get('sentiment_score', 0)}/10)]:
{news_report.get('macro_summary', '')}

[ESTRATÉGIA MATEMÁTICA ({math_report.get('technical_score', 0)}/100)]:
{math_report.get('math_summary', '')}

[CONTEXTO DE CARTEIRA]:
{portfolio_context}

[REGRAS DE OURO DO CIO]:
1. **Conflito de Viés**: Se Macro diz "Baixa" mas Técnica diz "Alta", AGUARDE ou entre com apenas 10% do capital (Teste de Mão).
2. **Kelly Criterion Pessimista**: Ajuste o tamanho da posição baseado na confiança, mas **MANTENHA SEMPRE 15% de reserva em BRL** para Preço Médio (DCA) em caso de queda.
3. **Stop Loss**: O CIO nunca entra sem um Stop Loss definido. Se o matemático não definiu, defina um baseado na volatilidade atual.
4. **CoVe (Chain of Verification)**: Em seu raciocínio, tente refutar a conclusão dos seus analistas. Se não conseguir, a ordem é válida.
5. **Anti-alucinação**: Trate o BLOCO_AUTORITATIVO como fonte única para saldo, ativos e preço de referência. Se um analista contradizer esses números, prefira AGUARDAR ou alinhe-se ao bloco.

[REQUISITOS]:
- Pense em voz alta (<think>): Realize o debate final, refute os analistas se houver falhas e calcule o risco real. Lembre-se da regra de 15% de reserva.
- Em caso de ambiguidade ou conflito, escolha sempre AGUARDAR.
- Proibido gerar decisões contraditórias no final (ex: escrever VENDER e também AGUARDAR).

[FORMATO DE RESPOSTA OBRIGATÓRIO]:
<think>
(Debate final, refutação e cálculo de risco em Português Brasileiro)
</think>
DECISAO_FINAL: (COMPRAR|VENDER|AGUARDAR) (PCT%) 
Exemplos:
- DECISAO_FINAL: COMPRAR 20%
- DECISAO_FINAL: VENDER 30%
- DECISAO_FINAL: AGUARDAR
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""

        result = self.llm_loader.generate(prompt, temperature=0.5)
        think = result.get("think", "")
        answer = result.get("answer", "")
        
        return f"<think>\n{think.strip()}\n</think>\n{answer.strip()}"
