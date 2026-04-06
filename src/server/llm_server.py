import os
import sys
from pathlib import Path
from typing import Optional

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"

from dotenv import load_dotenv

load_dotenv(Path(PROJECT_ROOT) / ".env", encoding="utf-8-sig")

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator
from loguru import logger

from src.tgr01.decision_parser import parse_cio_decision
from src.tgr01.live_execute import execute_market_order
from src.tgr01.model_registry import (
    list_gguf_basenames,
    resolve_cio_model_path,
    resolve_fallback_stable_path,
    resolve_gguf_path,
    resolve_math_model_path,
)
from src.tgr01.orchestrator import run_triade_sequential
from src.utils.config import get_settings, refresh_settings

refresh_settings()

# CUDA / DLL: reutiliza a mesma lógica do LLMLoader via import
import src.utils.llm_loader  # noqa: F401 — inicializa PATH/CUDA como no loader

app = FastAPI(title="TGR-01 LLM Server", version="1.1")


class StepRequest(BaseModel):
    ticker: str = "BTC"
    model: str = ""  # basename GGUF do CIO (opcional); Math vem de MATH_MODEL_PATH / registry
    history_hours: int = Field(default=48, ge=0, description="Horas de histórico (>= 0)")
    forecast_hours: int = Field(default=2, ge=0, description="Horizonte de previsão (>= 0)")


class ExecuteRequest(BaseModel):
    ticker: str = Field(..., description="BTC, ETH ou SOL")
    side: str = Field(..., description="buy ou sell")
    value_brl: Optional[float] = Field(None, description="Obrigatório para buy: custo em BRL > 0")
    qty: Optional[float] = Field(None, description="Obrigatório para sell: quantidade na base > 0")

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, v: str) -> str:
        t = (v or "").strip().upper()
        if t not in ("BTC", "ETH", "SOL"):
            raise ValueError("ticker deve ser BTC, ETH ou SOL")
        return t

    @field_validator("side")
    @classmethod
    def normalize_side(cls, v: str) -> str:
        s = (v or "").strip().lower()
        if s not in ("buy", "sell"):
            raise ValueError("side deve ser buy ou sell")
        return s

    @model_validator(mode="after")
    def require_side_params(self):
        if self.side == "buy":
            if self.value_brl is None or float(self.value_brl) <= 0:
                raise ValueError("Para buy informe value_brl > 0")
        else:
            if self.qty is None or float(self.qty) <= 0:
                raise ValueError("Para sell informe qty > 0")
        return self


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def get_models():
    models = list_gguf_basenames()
    logger.info(f"Modelos detectados: {len(models)} arquivos .gguf")
    return {"type": "model_list", "models": models}


@app.get("/mb-config")
def mb_config_status():
    """Indica se o .env tem credenciais MB (sem expor valores)."""
    s = get_settings()
    return {
        "mb_client_configured": bool(s.MB_CLIENT_ID and s.MB_CLIENT_SECRET),
        "mb_pin_configured": bool(s.MB_API_PIN),
        "enable_live_trading": s.ENABLE_LIVE_TRADING,
    }


@app.get("/gpu-check")
def gpu_check():
    try:
        from llama_cpp import llama_supports_gpu_offload

        supported = bool(llama_supports_gpu_offload())
    except Exception as e:
        return {"gpu_offload_supported": False, "error": str(e)}
    s = get_settings()
    return {
        "gpu_offload_supported": supported,
        "n_gpu_layers_math_default": s.N_GPU_LAYERS_MATH,
        "n_gpu_layers_cio_default": s.N_GPU_LAYERS_CIO,
        "n_ctx_default": s.N_CTX,
    }


@app.post("/step")
def post_step(req: StepRequest):
    logger.info(
        f"STEP: ticker={req.ticker}, cio_model={req.model!r}, hist={req.history_hours}, fc={req.forecast_hours}"
    )
    s = get_settings()
    cio_override = (req.model or "").strip() or None
    if s.LM_STUDIO_ENABLED:
        math_path = ""
        cio_path = ""
    else:
        math_path = resolve_math_model_path(None)
        cio_path = resolve_cio_model_path(cio_override)

        if not math_path or not os.path.isfile(math_path):
            math_path = resolve_gguf_path(cio_override) if cio_override else ""
        if not cio_path or not os.path.isfile(cio_path):
            cio_path = resolve_gguf_path(cio_override) if cio_override else ""
        if not cio_path or not os.path.isfile(cio_path):
            cio_path = resolve_fallback_stable_path()

        if not math_path or not os.path.isfile(math_path):
            return {"error": "Modelo Math/News não encontrado (MATH_MODEL_PATH ou GGUF Qwen em models/)."}
        if not cio_path or not os.path.isfile(cio_path):
            return {"error": "Modelo CIO não encontrado."}

    portfolio_context = (
        f"SALDO: R$ 100,00\nATIVOS: {{}}\n"
        f"PREÇO ATUAL: (consultado em produção via bridge)\n"
        f"CONTEXTO: Simulação HTTP /step"
    )

    try:
        out = run_triade_sequential(
            ticker=req.ticker,
            portfolio_context=portfolio_context,
            math_model_path=math_path,
            cio_model_path=cio_path,
            history_hours=req.history_hours,
            forecast_hours=req.forecast_hours,
            n_gpu_layers_math=s.N_GPU_LAYERS_MATH,
            n_gpu_layers_cio=s.N_GPU_LAYERS_CIO,
            n_ctx=s.N_CTX,
        )
        final_text = out["final_analysis"]
        parsed = parse_cio_decision(final_text)
        return {
            "type": "step_response",
            "ticker": req.ticker,
            "price": 0,
            "decision": parsed.action,
            "amount_pct": parsed.amount_pct,
            "analysis": final_text,
            "news_report": out["news_report"],
            "math_report": out["math_report"],
            "portfolio": {"capital": 100.0, "assets": {}},
            "total_value": 100.0,
            "history": [100.0],
            "difficulty": "live",
        }
    except Exception as e:
        logger.error(f"Falha no step: {e}")
        return {"error": str(e)}


@app.post("/execute")
def post_execute(req: ExecuteRequest):
    # Corpo validado pelo Pydantic (422) antes do gate — ticker/side/qty/value_brl coerentes.
    if not get_settings().ENABLE_LIVE_TRADING:
        raise HTTPException(status_code=403, detail="ENABLE_LIVE_TRADING=false no .env")
    r = execute_market_order(
        ticker=req.ticker,
        side=req.side,
        value_brl=req.value_brl,
        qty=req.qty,
    )
    if r.get("status") != "ok":
        raise HTTPException(status_code=400, detail=r.get("message", str(r)))
    return r


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
