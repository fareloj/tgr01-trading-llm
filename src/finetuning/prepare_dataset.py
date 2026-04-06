import pandas as pd
import json
import os
from loguru import logger

def prepare_dataset(data_dir: str = "data", output_file: str = "data/train_dataset.jsonl"):
    """
    Converte arquivos CSV da B3 em um formato JSONL pronto para instrução.
    """
    logger.info(f"Iniciando preparação do dataset a partir de {data_dir}...")
    
    dataset = []
    
    # Lista todos os arquivos analisados (CSV com indicadores)
    for file in os.listdir(data_dir):
        if file.endswith("_analyzed.csv") or (file.endswith(".csv") and "to" in file):
            ticker = file.split("_")[0]
            file_path = os.path.join(data_dir, file)
            
            logger.info(f"Processando arquivo: {file}")
            df = pd.read_csv(file_path)
            
            # Ajusta colunas dependendo do formato do CSV do yfinance
            available_cols = df.columns.tolist()
            # O yfinance às vezes coloca a data no índice ou em uma coluna chamada 'Date' ou 'Price'
            # No nosso caso, parece que 'Price' é a coluna da data ou índice
            cols_to_use = [c for c in ['Price', 'Close', 'High', 'Low', 'Volume'] if c in available_cols]
            
            # Criamos janelas de dados para o modelo aprender padrões
            for i in range(5, len(df), 5):
                subset = df.iloc[i-5:i]
                
                context = subset[cols_to_use].to_string(index=False)
                
                # Lógica simples de "gabarito" (etiqueta) baseada no preço futuro
                next_price = float(df.iloc[i]['Close']) if i < len(df) else float(subset.iloc[-1]['Close'])
                last_price = float(subset.iloc[-1]['Close'])
                
                if next_price > last_price * 1.01:
                    ideal_action = "COMPRA"
                elif next_price < last_price * 0.99:
                    ideal_action = "VENDA"
                else:
                    ideal_action = "AGUARDAR"
                
                instruction = {
                    "instruction": f"Analise o histórico recente de {ticker} e recomende uma ação.",
                    "input": f"Dados recentes:\n{context}",
                    "output": f"Baseado nos dados técnicos de {ticker}, a recomendação é {ideal_action}. O preço atual de {last_price:.2f} mostra uma tendência que sugere esta movimentação para as próximas sessões."
                }
                dataset.append(instruction)

    # Salva em JSONL
    with open(output_file, 'w', encoding='utf-8') as f:
        for entry in dataset:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            
    logger.success(f"Dataset preparado com {len(dataset)} exemplos em {output_file}")

if __name__ == "__main__":
    prepare_dataset()
