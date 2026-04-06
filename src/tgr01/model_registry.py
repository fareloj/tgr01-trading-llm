import os
import re
from pathlib import Path
from typing import List, Optional

from src.utils.config import settings


def _models_search_dirs() -> List[Path]:
    dirs: List[Path] = []
    base = Path(settings.BASE_MODELS_DIR)
    sub = ["trained_models", "GGUF", "TRIADE_ELITE"]
    for s in sub:
        p = base / s
        if p.is_dir():
            dirs.append(p)
    extra = os.getenv("MODELS_DIRS", "").strip()
    if extra:
        for part in extra.split(";"):
            part = part.strip()
            if not part:
                continue
            ep = Path(part)
            if ep.is_dir():
                dirs.append(ep)
    seen = set()
    out: List[Path] = []
    for d in dirs:
        key = str(d.resolve())
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def find_model_by_substring(name_part: str) -> str:
    """Primeiro .gguf cujo nome contém name_part (case-insensitive).

    Ordenação case-insensitive para não priorizar 'Q' maiúsculo sobre 'q' minúsculo
    (evita escolher Qwen3-14B-Q8 antes de qwen3-14b-q4_k_m).
    """
    needle = name_part.lower()
    for d in _models_search_dirs():
        try:
            files = [f for f in os.listdir(d) if f.lower().endswith(".gguf")]
            for file in sorted(files, key=str.lower):
                if needle in file.lower():
                    return str(d / file)
        except OSError:
            continue
    return ""


def _gguf_quant_rank_for_vram(basename: str) -> int:
    """Menor = preferido em GPU 12GB (Q4 antes de Q8)."""
    f = basename.lower()
    if "q4_k_m" in f or "q4-k-m" in f:
        return 0
    if "q4_k_s" in f:
        return 1
    if re.search(r"\.q4[^a-z0-9]", f) or re.search(r"q4_[01]", f):
        return 2
    if "q5" in f:
        return 3
    if "q6" in f:
        return 4
    if "q8" in f or "q8_0" in f:
        return 5
    return 6


def list_math_qwen_candidates(min_bytes: int = 100_000_000) -> List[str]:
    """
    GGUF com 'qwen' e '14b' (News+Math), ordenados por quantização favorável à RTX 12GB.
    """
    rows: List[tuple] = []
    for d in _models_search_dirs():
        try:
            files = [f for f in os.listdir(d) if f.lower().endswith(".gguf")]
        except OSError:
            continue
        for file in files:
            low = file.lower()
            if "qwen" not in low:
                continue
            if not ("14b" in low or "14-b" in low or "14_b" in low):
                continue
            fp = d / file
            try:
                sz = fp.stat().st_size
            except OSError:
                continue
            if sz < min_bytes:
                continue
            rows.append((_gguf_quant_rank_for_vram(file), low, str(fp)))
    rows.sort(key=lambda t: (t[0], t[1]))
    out: List[str] = []
    seen = set()
    for _, _, p in rows:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def list_cio_deepseek_candidates(min_bytes: int = 100_000_000) -> List[str]:
    """
    GGUF DeepSeek-R1 / Distill (CIO), Q4 antes de Q8. Exclui arquivos que são só Qwen sem DeepSeek.
    """
    rows: List[tuple] = []
    for d in _models_search_dirs():
        try:
            files = [f for f in os.listdir(d) if f.lower().endswith(".gguf")]
        except OSError:
            continue
        for file in files:
            low = file.lower()
            if "deepseek" not in low:
                continue
            fp = d / file
            try:
                sz = fp.stat().st_size
            except OSError:
                continue
            if sz < min_bytes:
                continue
            rows.append((_gguf_quant_rank_for_vram(file), low, str(fp)))
    rows.sort(key=lambda t: (t[0], t[1]))
    out: List[str] = []
    seen = set()
    for _, _, p in rows:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def resolve_gguf_path(model_name: str) -> str:
    """Resolve basename, caminho absoluto existente ou entrada em FIXED_MODELS."""
    if not model_name:
        return ""
    if os.path.isabs(model_name) and os.path.isfile(model_name):
        return model_name
    for p in settings.FIXED_MODELS:
        if os.path.basename(p) == model_name and os.path.isfile(p):
            return p
    for d in _models_search_dirs():
        fp = d / model_name
        if fp.is_file():
            return str(fp)
    return ""


def list_gguf_basenames() -> List[str]:
    seen = set()
    ordered: List[str] = []
    for d in _models_search_dirs():
        try:
            for f in sorted(os.listdir(d)):
                if f.lower().endswith(".gguf") and f not in seen:
                    seen.add(f)
                    ordered.append(f)
        except OSError:
            continue
    return ordered


def resolve_math_model_path(explicit_basename: Optional[str] = None) -> str:
    if explicit_basename:
        p = resolve_gguf_path(explicit_basename)
        if p:
            return p
    mp = (os.getenv("MATH_MODEL_PATH") or "").strip() or (settings.MATH_MODEL_PATH or "").strip()
    if mp and os.path.isfile(mp):
        return mp
    cands = list_math_qwen_candidates()
    if cands:
        return cands[0]
    return (
        find_model_by_substring("qwen3-14b")
        or find_model_by_substring("qwen2.5-14b")
        or find_model_by_substring("qwen")
    )


def resolve_cio_model_path(explicit_basename: Optional[str] = None) -> str:
    if explicit_basename:
        p = resolve_gguf_path(explicit_basename)
        if p:
            return p
    cp = (os.getenv("CIO_MODEL_PATH") or "").strip() or (settings.CIO_MODEL_PATH or "").strip()
    if cp and os.path.isfile(cp):
        return cp
    cands = list_cio_deepseek_candidates()
    if cands:
        return cands[0]
    return (
        find_model_by_substring("Distill-Qwen-14B")
        or find_model_by_substring("DeepSeek-R1-Distill-Qwen-14B")
        or find_model_by_substring("DeepSeek-R1")
    )


def resolve_fallback_stable_path() -> str:
    p = settings.DEEPSEEK_R1_PATH
    if p and os.path.isfile(p):
        return p
    cand = resolve_gguf_path("meta-llama-3-8b-instruct.Q4_K_M.gguf")
    return cand
