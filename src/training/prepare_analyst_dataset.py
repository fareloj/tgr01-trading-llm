
import json
import os
import pandas as pd
from loguru import logger

# Caminhos
DATA_DIR = "d:/IA/data"
OUTPUT_FILE = os.path.join(DATA_DIR, "analyst_training_dataset.jsonl")

def generate_analyst_examples():
    """Gera exemplos sintéticos e reais para o treinamento do Analista."""
    examples = []
    
    # Exemplo 1: Acumulação Wyckoff em BTC
    examples.append({
        "instruction": "Analise o BTC com histórico de 48h. RSI em 35, FVG detectado abaixo, Preço lateralizando após queda de 5%.",
        "response": """ANÁLISE: O par BTC-BRL apresenta uma estrutura clássica de Acumulação de Wyckoff na fase B. Após o Selling Climax (SC) e o Automatic Rally (AR), o preço está testando a liquidez inferior com um RSI em sobrevenda (35), indicando exaustão vendedora. O Fair Value Gap (FVG) detectado logo abaixo serve como um imã de preço para uma 'mola' (spring) antes da reversão. As notícias mostram pessimismo extremo, o que é combustível para o Smart Money acumular. Recomendo cautela no curtíssimo prazo mas preparação para alta.
JANELA: 120"""
    })

    # Exemplo 2: Distribuição Wyckoff em PETR4
    examples.append({
        "instruction": "Analise PETR4. Histórico 48h mostra alta de 8% sem volume. RSI em 82. Notícias positivas sobre dividendos.",
        "response": """ANÁLISE: PETR4 exibe sinais de Distribuição (UTAD - Upthrust After Distribution). A alta de 8% nas últimas 48h ocorreu com volume decrescente, sugerindo falta de interesse institucional na compra e possível 'pump' para despejo. O RSI em 82 (extrema sobrecompra) reforça a necessidade de correção. Apesar das notícias positivas sobre dividendos, o gráfico indica que o mercado já precificou o evento e está buscando liquidez no topo para vender. Evite compras agora.
JANELA: 30"""
    })

    # Exemplo 3: Tendência Forte de Alta (Markup)
    examples.append({
        "instruction": "Analise ETH. Rompimento de resistência de 48h com volume 3x acima da média. ADX em 45.",
        "response": """ANÁLISE: ETH entrou em fase de Markup acelerado. O rompimento da resistência principal de 48h foi validado por um volume institucional massivo (3x média), confirmando a força do movimento. O ADX em 45 indica uma tendência de alta extremamente forte e saudável. Não há divergências no RSI. O cenário é de continuação imediata. A janela de operação pode ser estendida para capturar o momentum.
JANELA: 180"""
    })

    # Adicionar mais 10-20 variações baseadas em indicadores técnicos reais se possível
    # ... (simplificado para este exemplo)

    return examples

def prepare():
    logger.info("Preparando dataset para o Fine-Tuning do Analista...")
    examples = generate_analyst_examples()
    
    # Formata para o formato Llama-3/DeepSeek
    formatted = []
    for ex in examples:
        text = f"""<|start_header_id|>system<|end_header_id|>
Você é o Analista Estratégico Sênior do TGR-01, especialista em leitura de fluxo e Wyckoff. Seu objetivo é filtrar o mercado e definir a JANELA de operação.<|eot_id|><|start_header_id|>user<|end_header_id|>
{ex['instruction']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
{ex['response']}<|eot_id|>"""
        formatted.append({"text": text})

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in formatted:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    logger.success(f"Dataset do Analista salvo em: {OUTPUT_FILE} ({len(formatted)} exemplos)")

if __name__ == "__main__":
    prepare()
