import pandas as pd
import numpy as np
import os
from src.trading.trading_agent import TradingAgent
from loguru import logger
import time

class TradingSimulation:
    def __init__(self, initial_capital: float = 300.0, target_capital: float = 800.0, model_name: str = "qwen"):
        self.capital = initial_capital
        self.target = target_capital
        self.initial_capital = initial_capital
        self.portfolio = {}  # {ticker: quantity}
        self.buy_prices = {} # {ticker: average_buy_price} para Stop-Loss
        self.history = [initial_capital]
        
        # Mapeamento de modelos
        models = {
            "llama8b": r"d:\IA\models\trained_models\DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf",
            "qwen14b": r"d:\IA\models\GGUF\Qwen3-14B-Q8_0.gguf", # Este ainda está em GGUF pois não foi treinado
            "deepseek14b": r"d:\IA\models\GGUF\deepseek-r1-distill-qwen-14b-q5_k_m.gguf",
            "deepseek32b": r"d:\IA\models\GGUF\deepseek-r1-distill-qwen-32b-q4_k_m.gguf",
            "fingpt": r"d:\IA\models\trained_models\FinGPT-MT-Llama-3-8B-LoRA-Q8_0.gguf"
        }
        
        self.model_path = models.get(model_name, models["llama8b"])
        self.agent = TradingAgent(self.model_path)
        logger.info(f"Simulação iniciada com {model_name}: Capital R$ {initial_capital}, Meta R$ {target_capital}")

    def get_price_at_step(self, ticker: str, step: int, mode: str = "bear") -> float:
        """Simula um preço baseado no modo de mercado (bull ou bear)."""
        data_path = f"data/{ticker}_2020-01-01_to_2026-03-18.csv"
        if not os.path.exists(data_path):
            return 0.0
        df = pd.read_csv(data_path)
        base_price = float(df['Close'].iloc[-(100-step)])
        
        if mode == "bear":
            # DIFICULDADE: Volatilidade de +/- 5% e queda sistemática
            market_stress = np.random.uniform(-0.05, 0.05) 
            trend = -0.01 * step 
        else:
            # BULL MARKET: Volatilidade de +/- 3% e alta sistemática de 2%
            market_stress = np.random.uniform(-0.03, 0.03)
            trend = 0.02 * step
            
        return base_price * (1 + market_stress + trend)

    def draw_chart(self):
        """Desenha um gráfico simples em modo texto da evolução do capital."""
        print("\n--- EVOLUÇÃO DO PATRIMÔNIO ---")
        max_val = max(self.history)
        min_val = min(self.history)
        range_val = max_val - min_val if max_val != min_val else 1
        
        rows = 10
        for r in range(rows, 0, -1):
            threshold = min_val + (range_val * r / rows)
            line = f"R${threshold:>6.2f} |"
            for val in self.history:
                if val >= threshold:
                    line += " █ "
                else:
                    line += "   "
            print(line)
        print("        " + "-" * (len(self.history) * 3))
        print(f"Saldo Atual: R$ {self.capital:.2f} | Meta: R$ {self.target:.2f}\n")

    def run(self, steps: int = 15, market_mode: str = "bear"): 
        tickers = ["PETR4", "VALE3", "ITUB4", "BBDC4", "ABEV3"]
        
        for i in range(steps):
            print(f"\n>>> RODADA {i+1}/{steps} [MODO: {market_mode.upper()}]")
            current_ticker = tickers[i % len(tickers)]
            current_price = self.get_price_at_step(current_ticker, i, mode=market_mode)
            
            logger.info(f"Analisando {current_ticker} - Preço Atual: R$ {current_price:.2f}")

            # --- REGRA DE STOP-LOSS PROGRAMÁTICO (7%) ---
            if current_ticker in self.portfolio:
                buy_price = self.buy_prices[current_ticker]
                drawdown = (current_price - buy_price) / buy_price
                if drawdown <= -0.07:
                    logger.warning(f"🚨 STOP-LOSS ATINGIDO em {current_ticker}! Queda de {drawdown*100:.1f}%. Vendendo automaticamente.")
                    qty = self.portfolio[current_ticker]
                    self.capital += qty * current_price
                    del self.portfolio[current_ticker]
                    del self.buy_prices[current_ticker]
                    self.history.append(self.capital) # Atualiza gráfico pós-venda
                    continue # Pula a decisão da IA para este ticker nesta rodada
            
            # Chama a IA para decidir com CONSCIÊNCIA DE PORTFÓLIO (Anti-Amnésia)
            data_file = f"data/{current_ticker}_2020-01-01_to_2026-03-18.csv"
            
            portfolio_desc = f"- Capital Disponível: R$ {self.capital:.2f}\n"
            portfolio_desc += f"- Meta: R$ {self.target:.2f}\n"
            portfolio_desc += "- Carteira Atual:\n"
            if not self.portfolio:
                portfolio_desc += "  - Vazia\n"
            else:
                for t, q in self.portfolio.items():
                    avg_p = self.buy_prices.get(t, 0)
                    portfolio_desc += f"  - {t}: {q} ações (Preço Médio: R$ {avg_p:.2f})\n"

            query = f"O preço de {current_ticker} agora é R$ {current_price:.2f}. Com base no meu saldo e carteira, o que devo fazer?"
            
            decision_text = self.agent.analyze_asset(current_ticker, data_file, portfolio_context=portfolio_desc, query=query)
            print(f"RESPOSTA DA IA:\n{decision_text}")

            # Lógica de execução: Limpa Markdown e remove 'amnésia'
            if "[ANÁLISE FINAL]:" in decision_text:
                decision = decision_text.split("[ANÁLISE FINAL]:")[1].upper().replace("*", "").strip()
            else:
                decision = decision_text.upper().replace("*", "").strip()

            if "COMPRAR" in decision and self.capital >= current_price:
                qty = int(self.capital // current_price)
                cost = qty * current_price
                self.capital -= cost
                # Atualiza preço médio de compra
                old_qty = self.portfolio.get(current_ticker, 0)
                old_price = self.buy_prices.get(current_ticker, 0)
                new_qty = old_qty + qty
                self.buy_prices[current_ticker] = ((old_qty * old_price) + (qty * current_price)) / new_qty
                self.portfolio[current_ticker] = new_qty
                logger.success(f"IA COMPROU {qty} de {current_ticker} a R$ {current_price:.2f}")
            
            elif "VENDER" in decision and current_ticker in self.portfolio:
                qty = self.portfolio[current_ticker]
                revenue = qty * current_price
                self.capital += revenue
                del self.portfolio[current_ticker]
                del self.buy_prices[current_ticker]
                logger.success(f"IA VENDEU {qty} de {current_ticker} a R$ {current_price:.2f}")
            
            else:
                logger.info("IA decidiu AGUARDAR ou não tem recursos.")

            # Atualiza histórico (Capital total = saldo + valor das ações)
            total_value = self.capital
            for t, q in self.portfolio.items():
                total_value += q * self.get_price_at_step(t, i)
            
            self.history.append(total_value)
            self.draw_chart()
            
            if total_value >= self.target:
                print("🏆 META ATINGIDA! A IA transformou R$ 100 em R$ 300!")
                break
            
            if total_value <= 50:
                print("🛑 STOP LOSS ATINGIDO! Perda de 50% do capital inicial.")
                break

if __name__ == "__main__":
    import sys
    
    # Capital Inicial: R$ 100 | Meta: R$ 800
    capital = 100.0
    target = 800.0
    
    model_choice = "qwen14b" # Padrão
    if len(sys.argv) > 1:
        model_choice = sys.argv[1]
        
    print(f"\n🚀 INICIANDO DESAFIO: R$ {capital} -> R$ {target}")
    print(f"🤖 MODELO: {model_choice.upper()}\n")
    
    sim = TradingSimulation(initial_capital=capital, target_capital=target, model_name=model_choice)
    sim.run(steps=15, market_mode="bull")
