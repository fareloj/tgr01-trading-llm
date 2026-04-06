"""
Blocos de contexto factuais para reduzir alucinação: data/hora, ticker, preço, notícias, série.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def build_news_grounding(ticker: str, news_items: List[str]) -> str:
    n = len(news_items) if news_items else 0
    return "\n".join(
        [
            "=== CONTEXTO_SISTEMA (obrigatório — não invente manchetes ou datas fora desta lista) ===",
            f"timestamp_utc: {utc_now_iso()}",
            f"ticker_alvo: {ticker}",
            f"quantidade_de_headlines_recebidas: {n}",
            "Se quantidade for 0, escreva no resumo que não há notícias coletadas nesta execução.",
            "=== FIM_CONTEXTO_SISTEMA ===",
            "",
        ]
    )


def build_math_grounding(
    ticker: str,
    yf_ticker: str,
    num_bars: int,
    last_bar_time: Optional[str] = None,
) -> str:
    lines = [
        "=== CONTEXTO_SISTEMA (obrigatório — indicadores abaixo vêm desta série) ===",
        f"timestamp_utc: {utc_now_iso()}",
        f"ticker_alvo: {ticker}",
        f"fonte_precos: Yahoo Finance | simbolo: {yf_ticker}",
        f"barras_no_historico_usado: {num_bars}",
    ]
    if last_bar_time:
        lines.append(f"timestamp_ultimo_candle_usado: {last_bar_time}")
    lines.extend(
        [
            "Não invente preços OHLC; use apenas o snapshot JSON [DADOS TÉCNICOS] abaixo.",
            "=== FIM_CONTEXTO_SISTEMA ===",
            "",
        ]
    )
    return "\n".join(lines)


def build_cio_ground_truth(
    ticker: str,
    portfolio_context: str,
    news_report: Dict[str, Any],
    math_report: Dict[str, Any],
    reference_price: Optional[float] = None,
    market_stats: Optional[Dict[str, Any]] = None,
) -> str:
    """Bloco único de verdade para saldo, preço, notícias e último fechamento da série técnica."""
    last_stats = math_report.get("last_stats") if isinstance(math_report, dict) else None
    last_close = None
    if isinstance(last_stats, dict):
        last_close = last_stats.get("Close")
        if last_close is None:
            last_close = last_stats.get("close")

    raw_news = str(news_report.get("raw_news") or "")
    tem_noticias = bool(raw_news.strip()) and "Sem notícias recentes" not in raw_news

    ms = market_stats or {}
    lines = [
        "=== BLOCO_AUTORITATIVO_DO_SISTEMA (use estes dados; não contradiga; não invente saldo/carteira/preço) ===",
        f"timestamp_utc: {utc_now_iso()}",
        f"ativo_analisado: {ticker}",
    ]
    if reference_price is not None and reference_price > 0:
        lines.append(f"preco_mercado_referencia_brl_ou_ativo: {reference_price}")
    elif reference_price is not None:
        lines.append("preco_mercado_referencia: nao disponivel nesta rodada (0 ou indisponivel)")

    if last_close is not None:
        lines.append(f"ultimo_close_serie_tecnica_yahoo: {last_close}")

    lines.append(f"noticias_coletadas_nesta_execucao: {'sim' if tem_noticias else 'nao'}")

    if ms:
        btc_c = ms.get("btc_change")
        sp_c = ms.get("sp500_change")
        if btc_c is not None:
            lines.append(f"contexto_mercado_btc_variacao_pct: {btc_c}")
        if sp_c is not None:
            lines.append(f"contexto_mercado_sp500_variacao_pct: {sp_c}")

    lines.extend(
        [
            "--- CARTEIRA_E_SALDO_TEXTO_OFICIAL (única fonte para caixa e ativos) ---",
            portfolio_context.strip(),
            "--- FIM_CARTEIRA ---",
            "",
            "Regras:",
            "1) Na decisão final, alinhe-se a saldo, ativos e PREÇO acima; se o texto da carteira disser R$, trate como BRL.",
            "2) Se algum número não aparecer acima, diga explicitamente 'não disponível nesta rodada' — não preencha de cabeça.",
            "3) Os analistas (macro/técnico) podem errar; em dúvida sobre conflito com este bloco, prefira AGUARDAR.",
            "=== FIM_BLOCO_AUTORITATIVO ===",
            "",
        ]
    )
    return "\n".join(lines)
