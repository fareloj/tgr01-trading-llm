from src.tgr01.decision_parser import parse_cio_decision


def test_decisao_final_line():
    text = """<think>
ok
</think>
DECISAO_FINAL: COMPRAR 25%
"""
    p = parse_cio_decision(text)
    assert p.action == "COMPRAR"
    assert p.amount_pct == 25


def test_aguardar():
    p = parse_cio_decision("DECISAO_FINAL: AGUARDAR")
    assert p.action == "AGUARDAR"
    assert p.amount_pct == 0
