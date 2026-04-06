import os
from typing import Any, Dict, Optional

from loguru import logger

from src.trading.execution_agent import ExecutionAgent
from src.trading.math_analyst import MathAnalystAgent
from src.trading.news_analyst import NewsAnalystAgent
from src.tgr01.model_registry import list_cio_deepseek_candidates, list_math_qwen_candidates
from src.utils.config import settings
from src.utils.lm_studio_loader import LMStudioLoader
from src.utils.llm_loader import LLMLoader


def _unique_paths(paths: list) -> list:
    seen = set()
    out = []
    for p in paths:
        if p and isinstance(p, str) and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _lm_studio_model_ids() -> tuple[str, str]:
    s = settings
    math_id = (s.LM_STUDIO_MODEL_MATH or s.LM_STUDIO_MODEL or "").strip()
    cio_id = (s.LM_STUDIO_MODEL_CIO or s.LM_STUDIO_MODEL or "").strip()
    if not math_id or not cio_id:
        raise RuntimeError(
            "LM_STUDIO_ENABLED: defina LM_STUDIO_MODEL_MATH e LM_STUDIO_MODEL_CIO "
            "(ou LM_STUDIO_MODEL como fallback para os dois)."
        )
    return math_id, cio_id


def _run_triade_via_lm_studio(
    ticker: str,
    portfolio_context: str,
    history_hours: int,
    forecast_hours: int,
    reference_price: Optional[float],
    market_stats: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    _ = forecast_hours
    math_id, cio_id = _lm_studio_model_ids()
    math_loader: Optional[LMStudioLoader] = None
    cio_loader: Optional[LMStudioLoader] = None
    try:
        logger.info(f"[Triade|LM Studio] Fase 1 — modelo Math/News: {math_id!r}")
        math_loader = LMStudioLoader(math_id)
        math_loader.load()
        news_agent = NewsAnalystAgent(loader=math_loader)
        math_agent = MathAnalystAgent(loader=math_loader)
        news_report = news_agent.analyze_news(ticker)
        math_report = math_agent.calculate_technical_setup(ticker, history_hours=history_hours)
        if cio_id != math_id:
            math_loader.unload()
        else:
            logger.info("[Triade|LM Studio] Math e CIO com o mesmo modelo — sem unload entre fases")
        math_loader = None

        if cio_id != math_id:
            logger.info(
                "[Triade|LM Studio] Fase 2 — modelo CIO diferente do Math; "
                "no LM Studio use um servidor que aceite o campo `model` por requisição "
                "ou carregue o modelo CIO antes desta fase."
            )
        logger.info(f"[Triade|LM Studio] Fase 2 — modelo CIO: {cio_id!r}")
        cio_loader = LMStudioLoader(cio_id)
        cio_loader.load()
        exec_agent = ExecutionAgent(loader=cio_loader)
        final_analysis = exec_agent.decide_final_trade(
            ticker,
            news_report,
            math_report,
            portfolio_context,
            reference_price=reference_price,
            market_stats=market_stats,
        )
        return {
            "news_report": news_report,
            "math_report": math_report,
            "final_analysis": final_analysis,
        }
    finally:
        if cio_loader is not None:
            try:
                cio_loader.unload()
            except Exception as e:
                logger.warning(f"Unload CIO (LM Studio): {e}")
        if math_loader is not None:
            try:
                math_loader.unload()
            except Exception as e:
                logger.warning(f"Unload Math (LM Studio): {e}")


def run_triade_sequential(
    ticker: str,
    portfolio_context: str,
    math_model_path: str,
    cio_model_path: str,
    history_hours: int = 48,
    forecast_hours: int = 2,
    n_gpu_layers_math: Optional[int] = None,
    n_gpu_layers_cio: Optional[int] = None,
    n_ctx: Optional[int] = None,
    reference_price: Optional[float] = None,
    market_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Pipeline: Qwen (ou modelo Math) → News + Math → unload → DeepSeek-R1 (CIO) → decisão.
    `forecast_hours` reservado para compatibilidade com a API; o Math já usa history_hours.
    """
    _ = forecast_hours
    n_ctx_eff = int(n_ctx if n_ctx is not None else settings.N_CTX)
    n_gpu_m = int(n_gpu_layers_math if n_gpu_layers_math is not None else settings.N_GPU_LAYERS_MATH)
    n_gpu_c = int(n_gpu_layers_cio if n_gpu_layers_cio is not None else settings.N_GPU_LAYERS_CIO)

    if settings.LM_STUDIO_ENABLED:
        return _run_triade_via_lm_studio(
            ticker=ticker,
            portfolio_context=portfolio_context,
            history_hours=history_hours,
            forecast_hours=forecast_hours,
            reference_price=reference_price,
            market_stats=market_stats,
        )

    if not math_model_path or not os.path.isfile(math_model_path):
        raise FileNotFoundError(f"Modelo Math inválido: {math_model_path}")
    if not cio_model_path or not os.path.isfile(cio_model_path):
        raise FileNotFoundError(f"Modelo CIO inválido: {cio_model_path}")

    math_loader: Optional[LLMLoader] = None
    cio_loader: Optional[LLMLoader] = None

    try:
        math_candidates = _unique_paths([math_model_path] + [x for x in list_math_qwen_candidates() if x != math_model_path])
        last_math_err: Optional[Exception] = None
        math_loader = None
        for mp in math_candidates:
            if not mp or not os.path.isfile(mp):
                continue
            try:
                logger.info(f"[Triade] Fase 1 — carregando analistas: {os.path.basename(mp)}")
                math_loader = LLMLoader(mp, n_gpu_layers=n_gpu_m, n_ctx=n_ctx_eff)
                math_loader.load()
                logger.success(f"[Triade] Math/Qwen ativo: {os.path.basename(mp)}")
                break
            except Exception as e:
                last_math_err = e
                logger.warning(f"[Triade] Falha ao carregar Math {os.path.basename(mp)}: {e}")
                try:
                    if math_loader is not None:
                        math_loader.unload()
                except Exception:
                    pass
                math_loader = None
        if math_loader is None:
            raise RuntimeError(
                f"Nenhum modelo Math (Qwen 14B) carregou. Tentativas: {[os.path.basename(x) for x in math_candidates if x]}. "
                f"Último erro: {last_math_err}"
            )

        news_agent = NewsAnalystAgent(loader=math_loader)
        math_agent = MathAnalystAgent(loader=math_loader)

        news_report = news_agent.analyze_news(ticker)
        math_report = math_agent.calculate_technical_setup(ticker, history_hours=history_hours)

        logger.info("[Triade] Descarregando modelo dos analistas (VRAM)")
        math_loader.unload()
        math_loader = None

        cio_candidates = _unique_paths([cio_model_path] + [x for x in list_cio_deepseek_candidates() if x != cio_model_path])
        last_cio_err: Optional[Exception] = None
        cio_loader = None
        for cp in cio_candidates:
            if not cp or not os.path.isfile(cp):
                continue
            try:
                logger.info(f"[Triade] Fase 2 — CIO: {os.path.basename(cp)}")
                cio_loader = LLMLoader(cp, n_gpu_layers=n_gpu_c, n_ctx=n_ctx_eff)
                cio_loader.load()
                logger.success(f"[Triade] CIO/DeepSeek ativo: {os.path.basename(cp)}")
                break
            except Exception as e:
                last_cio_err = e
                logger.warning(f"[Triade] Falha ao carregar CIO {os.path.basename(cp)}: {e}")
                try:
                    if cio_loader is not None:
                        cio_loader.unload()
                except Exception:
                    pass
                cio_loader = None
        if cio_loader is None:
            raise RuntimeError(
                f"Nenhum modelo CIO (DeepSeek-R1) carregou. Tentativas: {[os.path.basename(x) for x in cio_candidates if x]}. "
                f"Último erro: {last_cio_err}"
            )

        exec_agent = ExecutionAgent(loader=cio_loader)
        final_analysis = exec_agent.decide_final_trade(
            ticker,
            news_report,
            math_report,
            portfolio_context,
            reference_price=reference_price,
            market_stats=market_stats,
        )

        return {
            "news_report": news_report,
            "math_report": math_report,
            "final_analysis": final_analysis,
        }
    finally:
        if cio_loader is not None:
            try:
                cio_loader.unload()
            except Exception as e:
                logger.warning(f"Unload CIO: {e}")
        if math_loader is not None:
            try:
                math_loader.unload()
            except Exception as e:
                logger.warning(f"Unload Math: {e}")
