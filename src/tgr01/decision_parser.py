import re
from dataclasses import dataclass
from typing import Tuple


@dataclass
class ParsedCioDecision:
    """Decisão extraída da saída do CIO (ExecutionAgent)."""

    action: str  # COMPRAR | VENDER | AGUARDAR
    amount_pct: int


_FINAL_RE = re.compile(
    r"DECISAO_FINAL\s*:\s*(COMPRAR|VENDER|AGUARDAR)(?:\s+(\d{1,3}))?\s*%?",
    re.IGNORECASE,
)
_ACTION_RE = re.compile(
    r"\b(COMPRAR|VENDER|AGUARDAR)\b(?:\s+(\d{1,3}))?\s*%?",
    re.IGNORECASE,
)


def parse_cio_decision(analysis_text: str) -> ParsedCioDecision:
    """
    Extrai COMPRAR|VENDER|AGUARDAR e percentual da resposta do CIO.
    Prioriza a linha DECISAO_FINAL; senão usa heurística no trecho DECIS/[CONCLUSÃO].
    """
    if not analysis_text:
        return ParsedCioDecision("AGUARDAR", 0)

    txt = analysis_text
    upper = txt.upper()

    m_final = _FINAL_RE.search(upper)
    if m_final:
        action = m_final.group(1).upper()
        pct_raw = m_final.group(2)
        if action in ("COMPRAR", "VENDER"):
            pct = max(0, min(100, int(pct_raw))) if pct_raw else (50 if action == "COMPRAR" else 100)
            return ParsedCioDecision(action, pct)
        return ParsedCioDecision("AGUARDAR", 0)

    decis_pos = upper.find("DECIS")
    conclus_pos = upper.find("[CONCLUS")
    if decis_pos >= 0:
        scan = txt[decis_pos : decis_pos + 260]
    elif conclus_pos >= 0:
        scan = txt[conclus_pos:]
    else:
        scan = txt

    matches = [(m.start(), m.group(1).upper(), m.group(2)) for m in _ACTION_RE.finditer(scan)]
    if not matches:
        return ParsedCioDecision("AGUARDAR", 0)

    _, action, pct_raw = matches[-1]
    actions = {a for _, a, _ in matches}

    if ("COMPRAR" in actions or "VENDER" in actions) and "AGUARDAR" in actions and decis_pos < 0:
        return ParsedCioDecision("AGUARDAR", 0)

    if action in ("COMPRAR", "VENDER"):
        pct = max(0, min(100, int(pct_raw))) if pct_raw else (50 if action == "COMPRAR" else 100)
        return ParsedCioDecision(action, pct)
    return ParsedCioDecision("AGUARDAR", 0)


def parse_cio_decision_tuple(analysis_text: str) -> Tuple[str, int]:
    """Compatível com código legado que espera (decision, amount_pct)."""
    p = parse_cio_decision(analysis_text)
    return p.action, p.amount_pct
