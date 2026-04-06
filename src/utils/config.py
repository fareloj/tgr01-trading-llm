import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=str(env_path), encoding="utf-8-sig")


def _env_bool(key: str, default: bool = False) -> bool:
    v = os.getenv(key)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _env_int(key: str, fallback: int) -> int:
    v = os.getenv(key)
    if v is None or not str(v).strip():
        return fallback
    try:
        return int(v)
    except ValueError:
        return fallback


def _env_str(key: str, default: str) -> str:
    v = os.getenv(key)
    return v.strip() if v and str(v).strip() else default


def _env_optional_path(key: str) -> Optional[str]:
    v = os.getenv(key)
    if v is None or not str(v).strip():
        return None
    return str(v).strip()


def _first_non_empty_env(*names: str) -> Optional[str]:
    """Primeira variável de ambiente não vazia (aceita aspas acidentais no .env)."""
    for n in names:
        v = os.getenv(n)
        if v is None:
            continue
        s = str(v).strip().strip('"').strip("'")
        if s:
            return s
    return None


class Settings(BaseModel):
    """
    Configurações globais do projeto TGR-01.
    Utiliza Pydantic para validação e python-dotenv para carregar segredos.
    """

    # Mercado Bitcoin API (lê do .env — nomes alternativos para compatibilidade)
    MB_CLIENT_ID: Optional[str] = Field(
        default_factory=lambda: _first_non_empty_env(
            "MB_CLIENT_ID",
            "MERCADO_BITCOIN_CLIENT_ID",
            "MB_ID",
            "CLIENT_ID",
        )
    )
    MB_CLIENT_SECRET: Optional[str] = Field(
        default_factory=lambda: _first_non_empty_env(
            "MB_CLIENT_SECRET",
            "MERCADO_BITCOIN_CLIENT_SECRET",
            "MB_SECRET",
            "CLIENT_SECRET",
        )
    )
    MB_API_PIN: Optional[str] = Field(
        default_factory=lambda: _first_non_empty_env("MB_API_PIN", "MB_PIN", "API_PIN")
    )
    MB_SCOPE: str = Field(
        default_factory=lambda: _first_non_empty_env("MB_SCOPE", "MERCADO_BITCOIN_SCOPE")
        or "global",
    )

    # Configurações de Hardware e Caminhos
    CUDA_PATH: str = Field(
        default_factory=lambda: _env_str(
            "CUDA_PATH",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin",
        ),
        description="Caminho para o binário do CUDA",
    )

    BASE_MODELS_DIR: str = Field(
        default_factory=lambda: _env_str("BASE_MODELS_DIR", r"d:\IA\models"),
        description="Diretório base de modelos",
    )

    FIXED_MODELS: list[str] = Field(
        default_factory=lambda: [
            r"d:\IA\models\TRIADE_ELITE\qwen3-14b-q4_k_m.gguf",
            r"d:\IA\models\TRIADE_ELITE\DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
            r"d:\IA\models\trained_models\DeepSeek-R1-Elite-V2-Q8_0.gguf",
            r"d:\IA\models\GGUF\meta-llama-3-8b-instruct.Q4_K_M.gguf",
        ],
        description="Lista de modelos principais da Tríade",
    )

    # Modelos por papel (Tríade sequencial). Sobrescreva via .env.
    MATH_MODEL_PATH: Optional[str] = Field(
        default_factory=lambda: _env_optional_path("MATH_MODEL_PATH"),
        description="GGUF do analista Math/News (ex.: Qwen 14B)",
    )
    CIO_MODEL_PATH: Optional[str] = Field(
        default_factory=lambda: _env_optional_path("CIO_MODEL_PATH"),
        description="GGUF do CIO / ExecutionAgent (ex.: DeepSeek-R1 14B)",
    )

    DEEPSEEK_R1_PATH: str = Field(
        default_factory=lambda: _env_str(
            "DEEPSEEK_R1_PATH",
            r"d:\IA\models\GGUF\meta-llama-3-8b-instruct.Q4_K_M.gguf",
        ),
        description="Fallback estável (ex.: Llama-3 8B Q4)",
    )

    N_GPU_LAYERS: int = Field(
        default_factory=lambda: _env_int("N_GPU_LAYERS", 28),
        description="Camadas GPU padrão quando *_MATH / *_CIO não definidos",
    )
    N_GPU_LAYERS_MATH: int = Field(
        default_factory=lambda: _env_int("N_GPU_LAYERS_MATH", _env_int("N_GPU_LAYERS", 28)),
        description="Offload GPU na fase News+Math",
    )
    N_GPU_LAYERS_CIO: int = Field(
        default_factory=lambda: _env_int("N_GPU_LAYERS_CIO", _env_int("N_GPU_LAYERS", 28)),
        description="Offload GPU na fase CIO",
    )
    N_CTX: int = Field(
        default_factory=lambda: _env_int("N_CTX", 4096),
        description="Contexto de tokens (VRAM)",
    )
    N_BATCH: int = Field(
        default_factory=lambda: _env_int("N_BATCH", 512),
        description="Batch size para processamento",
    )

    ENABLE_LIVE_TRADING: bool = Field(
        default_factory=lambda: _env_bool("ENABLE_LIVE_TRADING", False),
        description="Permite POST /execute no llm_server (Mercado Bitcoin)",
    )

    # Configurações de Trading
    MAX_RISK_PER_TRADE: float = Field(default=0.02, description="Risco máximo por operação (2%)")
    MAX_DAILY_DRAWDOWN: float = Field(default=0.06, description="Drawdown máximo diário (6%)")

    LIVE_MIN_ORDER_BRL: float = Field(default=1.0, description="Valor mínimo por ordem LIVE (BRL)")
    LIVE_MAX_ORDER_BRL: float = Field(default=5.0, description="Valor máximo por ordem LIVE (BRL)")
    LIVE_ORDER_COOLDOWN_SEC: int = Field(default=90, description="Cooldown entre ordens LIVE (segundos)")
    LIVE_MAX_ORDERS_PER_HOUR: int = Field(default=30, description="Máximo de ordens LIVE por hora")

    # LM Studio (API OpenAI local em http://127.0.0.1:1234/v1) — evita carregar GGUF no Python
    LM_STUDIO_ENABLED: bool = Field(
        default_factory=lambda: _env_bool("LM_STUDIO_ENABLED", True),
        description="Usa LM Studio em vez de llama-cpp para News/Math e CIO (defina false para só GGUF local)",
    )
    LM_STUDIO_BASE_URL: str = Field(
        default_factory=lambda: _env_str("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1"),
        description="Base URL do servidor (inclui /v1)",
    )
    LM_STUDIO_ORIGIN: Optional[str] = Field(
        default_factory=lambda: _first_non_empty_env("LM_STUDIO_ORIGIN", "LM_STUDIO_API_ORIGIN"),
        description="Origem HTTP para API de gestão (/api/v1/...); se vazio, deriva de LM_STUDIO_BASE_URL",
    )
    LM_STUDIO_API_KEY: str = Field(
        default_factory=lambda: _env_str("LM_STUDIO_API_KEY", "lm-studio"),
        description="Bearer token (LM Studio aceita qualquer valor localmente)",
    )
    LM_STUDIO_MODEL_MATH: Optional[str] = Field(
        default_factory=lambda: _env_optional_path("LM_STUDIO_MODEL_MATH"),
        description="ID do modelo na fase News+Math (GET /v1/models no LM Studio)",
    )
    LM_STUDIO_MODEL_CIO: Optional[str] = Field(
        default_factory=lambda: _env_optional_path("LM_STUDIO_MODEL_CIO"),
        description="ID do modelo na fase CIO",
    )
    LM_STUDIO_MODEL: Optional[str] = Field(
        default_factory=lambda: _env_optional_path("LM_STUDIO_MODEL"),
        description="Fallback único se MATH/CIO não estiverem definidos",
    )
    LM_STUDIO_TIMEOUT_SEC: int = Field(
        default_factory=lambda: _env_int("LM_STUDIO_TIMEOUT_SEC", 600),
        description="Timeout HTTP por requisição (segundos)",
    )


settings = Settings()


def get_settings() -> Settings:
    return settings


def refresh_settings() -> Settings:
    """
    Recria `settings` a partir de os.environ.
    Chame após load_dotenv() se o .env for carregado depois do primeiro import de config.
    """
    global settings
    settings = Settings()
    return settings
