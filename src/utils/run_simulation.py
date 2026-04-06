import os
from src.trading.trading_agent import TradingAgent
from loguru import logger

def run_simulation():
    MODEL_PATH = r"d:\IA\models\trained_models\DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf"
    
    # 1. Inicializa o Agente
    logger.info("Iniciando Agente de Trading para Simulação...")
    agent = TradingAgent(MODEL_PATH)
    
    # 2. Ativos para simulação
    simulations = [
        {
            "ticker": "PETR4",
            "data_file": r"data\PETR4_2020-01-01_to_2026-03-18.csv",
            "query": "Com base no relatório de março de 2026 e nos dados técnicos, qual a sua recomendação para PETR4?"
        },
        {
            "ticker": "VALE3",
            "data_file": r"data\VALE3_2020-01-01_to_2026-03-18.csv",
            "query": "A Vale (VALE3) ainda é uma boa pagadora de dividendos considerando o cenário atual da China em 2026?"
        }
    ]
    
    for sim in simulations:
        print("\n" + "="*50)
        print(f"SIMULAÇÃO: {sim['ticker']}")
        print("="*50)
        
        try:
            result = agent.analyze_asset(
                ticker=sim['ticker'],
                data_file=sim['data_file'],
                query=sim['query']
            )
            print(f"\nANÁLISE DO LLAMA 3:\n{result}")
        except Exception as e:
            logger.error(f"Erro na simulação de {sim['ticker']}: {e}")

if __name__ == "__main__":
    run_simulation()
