"""
Cliente HTTP para o servidor local do LM Studio (API compatível com OpenAI).
load() marca uso lógico; unload() chama POST /api/v1/models/unload para liberar RAM no LM Studio.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

from loguru import logger

from src.utils.config import settings


def _parse_think_answer(full_text: str) -> tuple[str, str]:
    """Mesma lógica de extração que LLMLoader.generate para texto bruto."""
    think_content = ""
    final_answer = full_text
    normalized_text = full_text.replace("<|think|>", "<redacted_thinking>").replace("</|think|>", "</redacted_thinking>")
    if "<redacted_thinking>" in normalized_text:
        if "</redacted_thinking>" in normalized_text:
            parts = normalized_text.split("</redacted_thinking>", 1)
            think_content = parts[0].replace("<redacted_thinking>", "").strip()
            final_answer = parts[1].strip()
        else:
            think_content = normalized_text.replace("<redacted_thinking>", "").strip()
            final_answer = ""
    elif "[SALDO]" in full_text or "[ANÁLISE]" in full_text:
        if "[CONCLUSÃO]" in full_text:
            parts = full_text.split("[CONCLUSÃO]", 1)
            think_content = parts[0].strip()
            final_answer = "[CONCLUSÃO] " + parts[1].strip()
        else:
            think_content = full_text.strip()
            final_answer = ""
    return think_content, final_answer


def _origin_from_openai_base(openai_base: str) -> str:
    """http://host:1234/v1 -> http://host:1234"""
    u = openai_base.rstrip("/")
    lower = u.lower()
    if lower.endswith("/v1"):
        return u[: -len("/v1")].rstrip("/") or u
    parsed = urllib.parse.urlparse(u)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
    return u


def _management_origin() -> str:
    s = settings
    if s.LM_STUDIO_ORIGIN and str(s.LM_STUDIO_ORIGIN).strip():
        return str(s.LM_STUDIO_ORIGIN).strip().rstrip("/")
    return _origin_from_openai_base(s.LM_STUDIO_BASE_URL)


def _http_timeout_sec() -> int:
    return max(5, min(int(settings.LM_STUDIO_TIMEOUT_SEC), 600))


def _post_json(url: str, api_key: str, payload: dict) -> tuple[bool, Optional[int], str]:
    """POST JSON; retorna (sucesso_2xx, código_http_ou_None_se_erro_rede, corpo_ou_mensagem)."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=_http_timeout_sec()) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            code = getattr(resp, "status", None) or 200
            return (200 <= int(code) < 300), int(code), raw
    except urllib.error.HTTPError as e:
        try:
            raw = e.read().decode("utf-8", errors="replace")
        except Exception:
            raw = ""
        return False, int(e.code), raw or str(e.reason)
    except Exception as e:
        return False, None, str(e)


def _get_json(url: str, api_key: str) -> tuple[Optional[dict], str]:
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=_http_timeout_sec()) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw), ""
    except urllib.error.HTTPError as e:
        try:
            raw = e.read().decode("utf-8", errors="replace")
        except Exception:
            raw = ""
        return None, f"HTTP {e.code}: {raw or e.reason}"
    except json.JSONDecodeError as e:
        return None, f"JSON inválido: {e}"
    except Exception as e:
        return None, str(e)


def _unload_instance(origin: str, api_key: str, instance_id: str) -> bool:
    if not instance_id.strip():
        return False
    url = f"{origin.rstrip('/')}/api/v1/models/unload"
    ok, code, body = _post_json(url, api_key, {"instance_id": instance_id.strip()})
    if ok:
        logger.info(f"LM Studio: modelo descarregado (instance_id={instance_id!r})")
        return True
    if code == 404:
        logger.debug(f"LM Studio: unload 404 para {instance_id!r} (já ausente?)")
        return True
    logger.warning(f"LM Studio: falha ao descarregar {instance_id!r}: HTTP {code} {body[:300]}")
    return False


def _collect_instance_ids_for_model_key(data: dict, model_key: str) -> List[str]:
    out: List[str] = []
    seen = set()
    key = (model_key or "").strip()
    if not key:
        return out
    for m in data.get("models") or []:
        if not isinstance(m, dict):
            continue
        if (m.get("key") or "") != key:
            continue
        for inst in m.get("loaded_instances") or []:
            if not isinstance(inst, dict):
                continue
            iid = (inst.get("id") or "").strip()
            if iid and iid not in seen:
                seen.add(iid)
                out.append(iid)
    return out


def _unload_via_model_list(origin: str, api_key: str, model_id: str) -> bool:
    url = f"{origin.rstrip('/')}/api/v1/models"
    data, err = _get_json(url, api_key)
    if data is None:
        logger.warning(f"LM Studio: GET /api/v1/models falhou no fallback de unload: {err}")
        return False
    ids = _collect_instance_ids_for_model_key(data, model_id)
    if not ids:
        logger.debug(f"LM Studio: nenhuma instância carregada listada para key={model_id!r}")
        return False
    all_ok = True
    for iid in ids:
        if not _unload_instance(origin, api_key, iid):
            all_ok = False
    return all_ok


class LMStudioLoader:
    """Chama POST /v1/chat/completions no LM Studio; não carrega GGUF no processo Python."""

    def __init__(self, model_id: str, base_url: Optional[str] = None, api_key: Optional[str] = None):
        self.model_id = (model_id or "").strip()
        self.base_url = (base_url or settings.LM_STUDIO_BASE_URL).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.LM_STUDIO_API_KEY
        self._loaded = False

    def load(self) -> None:
        self._loaded = True
        logger.info(f"LM Studio: usando modelo remoto {self.model_id!r} (sem GGUF local)")

    def unload(self) -> None:
        self._loaded = False
        if not self.model_id:
            return
        origin = _management_origin()
        if not _unload_instance(origin, self.api_key, self.model_id):
            _unload_via_model_list(origin, self.api_key, self.model_id)

    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 2048) -> Dict[str, Any]:
        if not self.model_id:
            return {"think": "", "answer": "Erro: LM_STUDIO_MODEL_* não configurado.", "usage": {}}

        url = f"{self.base_url}/chat/completions"
        body = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "top_p": 0.9,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=settings.LM_STUDIO_TIMEOUT_SEC) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            msg = f"HTTP {e.code}: {err_body or e.reason}"
            logger.error(f"LM Studio request failed: {msg}")
            return {"think": "", "answer": f"Erro LM Studio: {msg}", "usage": {}}
        except urllib.error.URLError as e:
            logger.error(f"LM Studio connection: {e}")
            return {
                "think": "",
                "answer": f"Erro: não foi possível conectar ao LM Studio em {self.base_url}. Servidor ativo?",
                "usage": {},
            }
        except Exception as e:
            logger.error(f"LM Studio: {e}")
            return {"think": "", "answer": f"Erro: {e}", "usage": {}}

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return {"think": "", "answer": f"Erro: resposta JSON inválida do LM Studio", "usage": {}}

        choices = data.get("choices") or []
        if not choices:
            return {"think": "", "answer": "Erro: resposta sem choices do LM Studio.", "usage": data.get("usage") or {}}

        msg = (choices[0] or {}).get("message") or {}
        full_text = (msg.get("content") or "").strip()
        if not full_text and isinstance(choices[0], dict):
            full_text = (choices[0].get("text") or "").strip()

        logger.debug(f"LM Studio raw (trunc): {full_text[:500]!r}...")
        think_content, final_answer = _parse_think_answer(full_text)
        return {
            "think": think_content,
            "answer": final_answer,
            "usage": data.get("usage") or {},
        }
