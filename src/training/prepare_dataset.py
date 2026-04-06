import json
import os

def prepare_dataset():
    """
    Consolida os dados de trading_lessons.json e training_gold_set.jsonl 
    em um formato adequado para fine-tuning (Alpaca format).
    """
    gold_set_path = r"d:\IA\data\training_gold_set.jsonl"
    lessons_path = r"d:\IA\data\trading_lessons.json"
    output_path = r"d:\IA\data\finetune_dataset.json"
    
    dataset = []
    
    # 1. Processar Gold Set (Contém contexto e raciocínio completo)
    if os.path.exists(gold_set_path):
        print(f"Processando {gold_set_path}...")
        with open(gold_set_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    # Extrair o raciocínio e a decisão
                    analysis = data.get("analysis", "")
                    decision = data.get("decision", "")
                    context = data.get("context", "")
                    ticker = data.get("ticker", "BTC")
                    
                    # Formatar a saída com as tags <think>
                    if "<think>" not in analysis:
                        output = f"<think>\n{analysis}\n</think>\n{decision}"
                    else:
                        output = f"{analysis}\n{decision}" if decision not in analysis else analysis
                    
                    dataset.append({
                        "instruction": "Você é um Trader de Elite brasileiro. Analise o contexto de mercado e tome uma decisão agressiva em Português Brasileiro.",
                        "input": f"Ativo: {ticker}\nContexto: {context}",
                        "output": output
                    })
                except Exception as e:
                    print(f"Erro ao processar linha do gold set: {e}")

    # 2. Processar Lessons (Apenas resultados, precisamos ser criativos aqui)
    # Por enquanto, vamos focar no Gold Set que é mais rico. 
    # As lessons podem ser usadas para reforçar comportamentos em um estágio posterior (DPO/PPO).
    
    print(f"Total de exemplos coletados: {len(dataset)}")
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=4, ensure_ascii=False)
    
    print(f"Dataset salvo em {output_path}")

if __name__ == "__main__":
    prepare_dataset()
