"""
TGR-01 - SUITE DE TESTES COMPLETA
Testa todas as funções nativas da interface/bridge sem precisar abrir o Electron.
Execute: python teste.py
"""

import subprocess
import sys
import json
import time
import os
import threading

# ─────────────────────────────────────────────
# Configurações
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BRIDGE_PATH = os.path.join(BASE_DIR, "gui", "bridge.py")
VENV_PYTHON = os.path.join(BASE_DIR, ".venv", "Scripts", "python.exe")
PYTHON = VENV_PYTHON if os.path.exists(VENV_PYTHON) else sys.executable

TIMEOUT_FAST = 15    # segundos — comandos rápidos (preço, modelos, etc.)
TIMEOUT_HEAVY = 120  # segundos — comandos pesados (step com IA)

# ─────────────────────────────────────────────
# Cores para terminal
# ─────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

results = []

def ok(name, detail=""):
    msg = f"{GREEN}✅ PASS{RESET} [{name}]"
    if detail:
        msg += f"  →  {detail}"
    print(msg)
    results.append(("PASS", name, detail))

def fail(name, detail=""):
    msg = f"{RED}❌ FAIL{RESET} [{name}]"
    if detail:
        msg += f"  →  {detail}"
    print(msg)
    results.append(("FAIL", name, detail))

def warn(name, detail=""):
    msg = f"{YELLOW}⚠️  WARN{RESET} [{name}]"
    if detail:
        msg += f"  →  {detail}"
    print(msg)
    results.append(("WARN", name, detail))

# ─────────────────────────────────────────────
# Comunicação com o Bridge
# ─────────────────────────────────────────────
class BridgeSession:
    """Abre o bridge.py como subprocess e conversa via stdin/stdout JSON."""

    def __init__(self):
        self.proc = subprocess.Popen(
            [PYTHON, BRIDGE_PATH],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=BASE_DIR,
        )
        self._responses = []
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        time.sleep(2)  # aguarda bridge inicializar

    def _read_loop(self):
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                with self._lock:
                    self._responses.append(data)
            except Exception:
                pass  # ignora linhas não-JSON

    def send(self, payload: dict):
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
        except Exception as e:
            print(f"  [send error] {e}")

    def collect(self, wait_type=None, timeout=TIMEOUT_FAST, count=1):
        """Aguarda e retorna as respostas recebidas. Se wait_type, filtra por type."""
        deadline = time.time() + timeout
        found = []
        while time.time() < deadline:
            with self._lock:
                if wait_type:
                    matched = [r for r in self._responses if isinstance(r, dict) and r.get("type") == wait_type]
                    # Adicionado: capturar erros enquanto espera
                    errors = [r for r in self._responses if isinstance(r, dict) and r.get("type") == "error"]
                    if errors:
                        for err in errors:
                            print(f"  {RED}[BRIDGE ERROR] {err.get('message')}{RESET}")
                            self._responses.remove(err)

                    if len(matched) >= count:
                        for r in matched:
                            self._responses.remove(r)
                        return matched
                else:
                    if self._responses:
                        got = list(self._responses)
                        self._responses.clear()
                        return got
            time.sleep(0.2)
        return []

    def flush(self):
        with self._lock:
            self._responses.clear()

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.terminate()
        except Exception:
            pass


# ─────────────────────────────────────────────
# TESTES
# ─────────────────────────────────────────────

def test_bridge_init(b: BridgeSession):
    """T01 — Bridge inicia e emite status_log"""
    print(f"\n{CYAN}{BOLD}── T01  Bridge Inicialização ──{RESET}")
    logs = b.collect(wait_type="status_log", timeout=5)
    if logs:
        ok("bridge_init", logs[0].get("message", "")[:80])
    else:
        warn("bridge_init", "Nenhum status_log recebido em 5s (pode ser normal)")


def test_list_models(b: BridgeSession):
    """T02 — Listar modelos GGUF disponíveis"""
    print(f"\n{CYAN}{BOLD}── T02  Listar Modelos ──{RESET}")
    b.flush()
    b.send({"cmd": "list_models"})
    res = b.collect(wait_type="model_list", timeout=TIMEOUT_FAST)
    if not res:
        fail("list_models", "Sem resposta model_list")
        return
    models = res[0].get("models", [])
    if models:
        ok("list_models", f"{len(models)} modelo(s): {models}")
    else:
        fail("list_models", "Lista de modelos vazia")


def test_get_price_btc(b: BridgeSession):
    """T03 — Preço ao vivo BTC via MB API"""
    print(f"\n{CYAN}{BOLD}── T03  Preço Ao Vivo BTC ──{RESET}")
    b.flush()
    b.send({"cmd": "get_price", "ticker": "BTC"})
    res = b.collect(wait_type="live_price", timeout=TIMEOUT_FAST)
    if not res:
        fail("get_price_btc", "Sem resposta live_price")
        return
    price = res[0].get("price", 0)
    if price > 0:
        ok("get_price_btc", f"R$ {price:,.2f}")
    else:
        fail("get_price_btc", f"Preço inválido: {price}")


def test_get_price_eth(b: BridgeSession):
    """T04 — Preço ao vivo ETH via MB API"""
    print(f"\n{CYAN}{BOLD}── T04  Preço Ao Vivo ETH ──{RESET}")
    b.flush()
    b.send({"cmd": "get_price", "ticker": "ETH"})
    res = b.collect(wait_type="live_price", timeout=TIMEOUT_FAST)
    if not res:
        warn("get_price_eth", "Sem resposta (ETH pode não estar disponível)")
        return
    price = res[0].get("price", 0)
    if price > 0:
        ok("get_price_eth", f"R$ {price:,.2f}")
    else:
        warn("get_price_eth", "Preço = 0 (sem suporte MB para ETH BRL?)")


def test_history_btc(b: BridgeSession):
    """T05 — Histórico de preços BTC (30 dias)"""
    print(f"\n{CYAN}{BOLD}── T05  Histórico BTC 30 dias ──{RESET}")
    b.flush()
    b.send({"cmd": "history", "ticker": "BTC", "timeframe": 30})
    res = b.collect(wait_type="price_history", timeout=30)
    if not res:
        fail("history_btc", "Sem resposta price_history")
        return
    candles = res[0].get("candles", [])
    if len(candles) > 0:
        last = candles[-1]
        ok("history_btc", f"{len(candles)} candles | último close: R$ {last.get('close', 0):,.0f}")
    else:
        fail("history_btc", "0 candles retornados")


def test_history_1d(b: BridgeSession):
    """T06 — Histórico BTC 1 dia"""
    print(f"\n{CYAN}{BOLD}── T06  Histórico BTC 1 dia ──{RESET}")
    b.flush()
    b.send({"cmd": "history", "ticker": "BTC", "timeframe": 1})
    res = b.collect(wait_type="price_history", timeout=TIMEOUT_FAST)
    if not res:
        fail("history_1d", "Sem resposta")
        return
    candles = res[0].get("candles", [])
    if candles:
        ok("history_1d", f"{len(candles)} candles nas últimas 24h")
    else:
        warn("history_1d", "Sem candles (possível limite de rate)")


def test_mb_auth(b: BridgeSession):
    """T07 — Autenticação OAuth MB"""
    print(f"\n{CYAN}{BOLD}── T07  MB Auth (OAuth) ──{RESET}")
    b.flush()
    b.send({"cmd": "mb_auth_test"})
    res = b.collect(wait_type="mb_auth_test", timeout=TIMEOUT_FAST)
    if not res:
        fail("mb_auth", "Sem resposta mb_auth_test")
        return
    authorized = res[0].get("authorized", False)
    if authorized:
        ok("mb_auth", "Token OAuth válido")
    else:
        fail("mb_auth", f"Auth falhou: {res[0].get('error', 'erro desconhecido')}")


def test_mb_fees(b: BridgeSession):
    """T08 — Taxas MB para BTC"""
    print(f"\n{CYAN}{BOLD}── T08  MB Fees BTC ──{RESET}")
    b.flush()
    b.send({"cmd": "mb_fees", "asset": "BTC"})
    res = b.collect(wait_type="mb_fees", timeout=TIMEOUT_FAST)
    if not res:
        fail("mb_fees_btc", "Sem resposta mb_fees")
        return
    data = res[0].get("data", {})
    if data and res[0].get("asset") == "BTC":
        ok("mb_fees_btc", f"withdrawal_fee={data.get('withdrawal_fee','?')} | min_withdraw={data.get('withdraw_minimum','?')}")
    else:
        fail("mb_fees_btc", str(res[0]))


def test_mb_fees_invalid(b: BridgeSession):
    """T09 — Taxas MB para ativo inválido (deve retornar erro controlado)"""
    print(f"\n{CYAN}{BOLD}── T09  MB Fees Ativo Inválido ──{RESET}")
    b.flush()
    b.send({"cmd": "mb_fees", "asset": "XPTO"})
    res = b.collect(wait_type="mb_fees", timeout=TIMEOUT_FAST)
    if res and res[0].get("error"):
        ok("mb_fees_invalid", f"Erro controlado: {res[0]['error']}")
    else:
        fail("mb_fees_invalid", "Deveria retornar error mas não retornou")


def test_demo_mode(b: BridgeSession):
    """T10 — Ativar modo DEMO"""
    print(f"\n{CYAN}{BOLD}── T10  Modo de Conta DEMO ──{RESET}")
    b.flush()
    b.send({"cmd": "set_account_mode", "mode": "demo"})
    res = b.collect(wait_type="status_log", timeout=TIMEOUT_FAST)
    if res:
        ok("demo_mode", "Modo alternado para DEMO")
    else:
        warn("demo_mode", "Sem confirmação via status_log")


def test_live_mode(b: BridgeSession):
    """T11 — Ativar modo LIVE"""
    print(f"\n{CYAN}{BOLD}── T11  Modo de Conta LIVE ──{RESET}")
    b.flush()
    b.send({"cmd": "set_account_mode", "mode": "live"})
    res = b.collect(wait_type="status_log", timeout=TIMEOUT_FAST)
    if res:
        ok("live_mode", res[0].get("message", "")[:80])
    else:
        fail("live_mode", "Sem status_log após set_account_mode live")


def test_account_balance_live(b: BridgeSession):
    """T12 — Saldo da conta LIVE"""
    print(f"\n{CYAN}{BOLD}── T12  Saldo Conta LIVE ──{RESET}")
    b.flush()
    b.send({"cmd": "account_balance"})
    res = b.collect(wait_type="account_balance", timeout=TIMEOUT_FAST)
    if not res:
        fail("balance_live", "Sem resposta account_balance")
        return
    d = res[0]
    mode = d.get("mode", "?")
    data = d.get("data", {})
    btc_qty = data.get("assets", {}).get("BTC", 0) if isinstance(data.get("assets"), dict) else 0
    cap = data.get("capital_brl", 0)
    ok("balance_live", f"mode={mode} | BRL={cap} | BTC={btc_qty:.8f}")


def test_auto_exec_off(b: BridgeSession):
    """T13 — Auto Exec OFF"""
    print(f"\n{CYAN}{BOLD}── T13  Auto Exec OFF ──{RESET}")
    b.flush()
    b.send({"cmd": "set_auto_exec", "enabled": False})
    res = b.collect(wait_type="status_log", timeout=TIMEOUT_FAST)
    if res and "OFF" in res[0].get("message", ""):
        ok("auto_exec_off", "Auto Exec desativado")
    else:
        warn("auto_exec_off", f"Resposta inesperada: {res}")


def test_auto_exec_on(b: BridgeSession):
    """T14 — Auto Exec ON (sem executar orders reais — apenas toggle)"""
    print(f"\n{CYAN}{BOLD}── T14  Auto Exec ON ──{RESET}")
    b.flush()
    b.send({"cmd": "set_auto_exec", "enabled": True})
    res = b.collect(wait_type="status_log", timeout=TIMEOUT_FAST)
    if res and "ON" in res[0].get("message", ""):
        ok("auto_exec_on", "Auto Exec ativado")
        # Desativa imediatamente por segurança
        b.send({"cmd": "set_auto_exec", "enabled": False})
        warn("auto_exec_on", "⚠️  Auto Exec desativado novamente por segurança")
    else:
        warn("auto_exec_on", f"Resposta inesperada: {res}")


def test_reset_demo(b: BridgeSession):
    """T15 — Reset da simulação DEMO"""
    print(f"\n{CYAN}{BOLD}── T15  Reset Simulação DEMO ──{RESET}")
    b.flush()
    b.send({"cmd": "set_account_mode", "mode": "demo"})
    time.sleep(0.5)
    b.send({
        "cmd": "reset",
        "difficulty": "normal",
        "capital": 500.0,
        "target": 800.0,
        "timeframe": 30
    })
    res = b.collect(wait_type="status_log", timeout=TIMEOUT_FAST)
    if res:
        ok("reset_demo", "Simulação resetada com capital=R$500")
    else:
        fail("reset_demo", "Sem confirmação de reset")


def test_chat_guidance(b: BridgeSession):
    """T16 — Envio de instrução de guidance para a IA"""
    print(f"\n{CYAN}{BOLD}── T16  Chat / Guidance ──{RESET}")
    b.flush()
    b.send({"cmd": "chat", "message": "Seja conservador e prefira AGUARDAR"})
    # chat não tem resposta específica, apenas logs
    time.sleep(1)
    ok("chat_guidance", "Instrução enviada (sem resposta esperada)")


def test_step_demo(b: BridgeSession):
    """T17 — Ciclo completo da Tríade IA em modo DEMO (mais lento)"""
    print(f"\n{CYAN}{BOLD}── T17  Ciclo Completo Tríade (DEMO) ──{RESET}")
    print(f"  {YELLOW}⏳ Este teste pode demorar até {TIMEOUT_HEAVY}s (carregando modelo)...{RESET}")
    b.flush()
    b.send({"cmd": "set_account_mode", "mode": "demo"})
    time.sleep(0.5)
    b.send({
        "cmd": "step",
        "ticker": "BTC",
        "model": "meta-llama-3-8b-instruct.Q4_K_M.gguf",  # usa o mais rápido
        "analyst_enabled": True,
        "history_hours": 24,
        "forecast_hours": 1
    })
    res = b.collect(wait_type="step_response", timeout=TIMEOUT_HEAVY)
    if not res:
        fail("step_demo", f"Sem step_response em {TIMEOUT_HEAVY}s")
        return
    d = res[0]
    if d.get("error"):
        fail("step_demo", f"Erro: {d['error'][:120]}")
        return
    decision = d.get("decision", "?")
    price = d.get("price", 0)
    ok("step_demo", f"Decisão={decision} | Preço=R${price:,.0f} | Análise={str(d.get('analysis',''))[:80]}...")


def test_system_stats(b: BridgeSession):
    """T18 — Estatísticas de hardware (CPU/GPU/VRAM)"""
    print(f"\n{CYAN}{BOLD}── T18  Estatísticas de Hardware ──{RESET}")
    b.flush()
    res = b.collect(wait_type="system_stats", timeout=5)
    if res:
        d = res[0]
        ok("system_stats",
           f"CPU={d.get('cpu',0):.1f}% | GPU={d.get('gpu',0):.1f}% | "
           f"VRAM={d.get('vram',0):.1f}% ({d.get('vram_mb',0):.0f}MB) | RAM={d.get('ram',0):.1f}%")
    else:
        warn("system_stats", "Monitor de hardware não emitiu em 5s (pode ser normal no início)")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print(f"\n{BOLD}{CYAN}{'═'*58}{RESET}")
    print(f"{BOLD}{CYAN}   TGR-01 — SUITE DE TESTES COMPLETA{RESET}")
    print(f"{BOLD}{CYAN}   {time.strftime('%d/%m/%Y %H:%M:%S')}{RESET}")
    print(f"{BOLD}{CYAN}{'═'*58}{RESET}\n")

    print(f"  Python  : {PYTHON}")
    print(f"  Bridge  : {BRIDGE_PATH}")
    print(f"\n{YELLOW}  Iniciando Bridge...{RESET}")

    b = BridgeSession()

    try:
        # Testes rápidos (sem IA)
        test_bridge_init(b)
        test_list_models(b)
        test_get_price_btc(b)
        test_get_price_eth(b)
        test_history_btc(b)
        test_history_1d(b)
        test_mb_auth(b)
        test_mb_fees(b)
        test_mb_fees_invalid(b)
        test_demo_mode(b)
        test_live_mode(b)
        test_account_balance_live(b)
        test_auto_exec_off(b)
        test_auto_exec_on(b)
        test_reset_demo(b)
        test_chat_guidance(b)
        test_system_stats(b)

        # Pergunta antes do teste pesado
        print(f"\n{YELLOW}{'─'*58}{RESET}")
        print(f"{YELLOW}  T17 executa a Tríade IA completa (pode demorar 2-5min).{RESET}")
        resp = input(f"  Executar T17 [step_demo]? (s/N): ").strip().lower()
        if resp == "s":
            test_step_demo(b)
        else:
            warn("step_demo", "Pulado pelo usuário")

    finally:
        b.close()

    # ── Relatório Final ──
    passed = sum(1 for r in results if r[0] == "PASS")
    failed = sum(1 for r in results if r[0] == "FAIL")
    warned = sum(1 for r in results if r[0] == "WARN")
    total  = len(results)

    print(f"\n{BOLD}{CYAN}{'═'*58}{RESET}")
    print(f"{BOLD}  RESULTADO FINAL{RESET}")
    print(f"{'═'*58}")
    print(f"  {GREEN}✅ PASS : {passed:>3}{RESET}")
    print(f"  {YELLOW}⚠️  WARN : {warned:>3}{RESET}")
    print(f"  {RED}❌ FAIL : {failed:>3}{RESET}")
    print(f"  {'─'*28}")
    print(f"  TOTAL   : {total:>3}")
    print(f"{BOLD}{CYAN}{'═'*58}{RESET}\n")

    if failed > 0:
        print(f"{RED}  Testes com falha:{RESET}")
        for r in results:
            if r[0] == "FAIL":
                print(f"    ❌ [{r[1]}] {r[2][:100]}")
        print()

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
