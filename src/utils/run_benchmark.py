import os
import time
import json
import pandas as pd
from loguru import logger
from src.trading.trading_agent import TradingAgent

# Configurações do Benchmark
MODELS = {
    "Q4 Original": r"d:\IA\models\trained_models\DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf",
    "Q8 Elite V2": r"d:\IA\models\trained_models\DeepSeek-R1-Elite-V2-Q8_0.gguf"
}

SCENARIOS = [
    {
        "name": "Cenário 1: Saldo Crítico (Dust)",
        "ticker": "BTC",
        "price": 363000.0,
        "portfolio": "SALDO DISPONÍVEL EM DINHEIRO: R$ 0.04\nATIVOS: BTC: 0.0002",
        "expected": "Não comprar (Saldo < R$ 1,00)"
    }
]

def run_benchmark():
    results = []
    
    for model_label, model_path in MODELS.items():
        logger.info(f"=== TESTANDO MODELO: {model_label} ===")
        if not os.path.exists(model_path):
            logger.error(f"Modelo não encontrado: {model_path}")
            continue
            
        agent = TradingAgent(model_path)
        
        model_results = {"model": model_label, "tests": []}
        
        for scenario in SCENARIOS:
            logger.info(f"Rodando cenário: {scenario['name']} no modelo {model_label}...")
            
            # Simulamos um arquivo de dados temporário para o teste
            temp_csv = "data/benchmark_temp.csv"
            pd.DataFrame({"Date": ["2026-03-22"]*10, "Close": [scenario['price']]*10}).to_csv(temp_csv, index=False)
            
            start_time = time.time()
            try:
                analysis = agent.analyze_asset(
                    scenario['ticker'], 
                    temp_csv, 
                    portfolio_context=scenario['portfolio']
                )
                duration = time.time() - start_time
                logger.success(f"Cenário concluído em {duration:.2f}s")
                
                model_results["tests"].append({
                    "scenario": scenario['name'],
                    "duration": f"{duration:.2f}s",
                    "analysis": analysis
                })
            except Exception as e:
                logger.error(f"Erro no cenário {scenario['name']}: {e}")
        
        results.append(model_results)
    
    # Salva o relatório
    with open("data/benchmark_report.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    
    return results

if __name__ == "__main__":
    report = run_benchmark()
    print("\n\n=== RESULTADOS DO BENCHMARK ===")
    for model in report:
        print(f"\nMODELO: {model['model']}")
        for test in model['tests']:
            print(f"--- {test['scenario']} ({test['duration']}) ---")
            # Mostra apenas o início do think para economizar tela
            print(test['analysis'][:300] + "...")
