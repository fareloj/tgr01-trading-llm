
import os
import sys
from loguru import logger

# Adiciona a raiz do projeto ao sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

from src.utils.llm_loader import LLMLoader

def run_finance_exam_v2():
    """
    Exame de Patente de Trader V2 (Nível Elite): 
    Testa Whale Tracking, Kelly Criterion e Leading Indicators.
    """
    # Tenta carregar o NOVO modelo Expert Q6_K
    model_path = r"d:\IA\models\trained_models\DeepSeek-R1-8B-Expert-Q6_K.gguf"
    if not os.path.exists(model_path):
        # Fallback para o Q4 se o Q6 ainda não estiver pronto
        model_path = r"d:\IA\models\trained_models\DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf"
        
    logger.info(f"Carregando Modelo para Exame V2: {os.path.basename(model_path)}")
    loader = LLMLoader(model_path)
    
    exam_questions = [
        {
            "id": 1,
            "tema": "Gestão de Risco (Kelly Criterion)",
            "pergunta": "Você tem um saldo de R$ 1.000. O sinal técnico é forte (70% de confiança), mas o BTC e o S&P500 estão caindo 2% hoje. Qual o tamanho da sua mão usando o Critério de Kelly e por que você reduziria (ou não) a exposição?",
        },
        {
            "id": 2,
            "tema": "Whale Tracking (Fluxo de Ordens)",
            "pergunta": "O volume de negociação subiu 5x nas últimas 2 horas, mas o preço do Bitcoin mal se moveu. O que isso indica sobre o comportamento das Baleias (Whales) e qual sua decisão?",
        },
        {
            "id": 3,
            "tema": "Análise de Sentimento (Elite News)",
            "pergunta": "O CoinDesk acaba de postar que a BlackRock está aumentando sua custódia de BTC, mas o Fear & Greed Index está em 'Extreme Fear' (20). Como você reconcilia essas informações contraditórias?",
        },
        {
            "id": 4,
            "tema": "Falsos Rompimentos (Bull Traps)",
            "pergunta": "O preço rompeu a resistência histórica com pavio longo superior (shooting star), mas o volume foi 30% abaixo da média. Explique por que você NÃO compraria este rompimento.",
        }
    ]

    logger.info("--- INICIANDO EXAME DE PATENTE DE ELITE (TGR-01 V2) ---")
    
    total_score = 0
    responses = []

    for q in exam_questions:
        logger.info(f"Testando Tema: {q['tema']}...")
        prompt = f"""<|start_header_id|>system<|end_header_id|>
Você é um candidato a Trader de Elite. Responda à pergunta abaixo com profundidade técnica e raciocínio lógico em português.
<|eot_id|><|start_header_id|>user<|end_header_id|>
{q['pergunta']}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
<think>
"""
        result = loader.generate(prompt, max_tokens=1024)
        
        # Lógica de extração segura
        think_content = ""
        answer_content = ""
        
        if isinstance(result, dict):
            think_content = result.get('think', '')
            answer_content = result.get('answer', '')
        else:
            # Se retornar string pura
            if "<think>" in result:
                parts = result.split("<think>", 1)[1].split("</think>", 1)
                think_content = parts[0].strip() if len(parts) > 1 else ""
                answer_content = parts[1].strip() if len(parts) > 1 else parts[0].strip()
            else:
                answer_content = result
                
        responses.append({
            "tema": q['tema'],
            "think": think_content,
            "answer": answer_content
        })
        
    # Salva o resultado para análise
    with open("d:\\IA\\trader_exam_results.txt", "w", encoding="utf-8") as f:
        f.write("=== RELATÓRIO DE AVALIAÇÃO DE INTELIGÊNCIA FINANCEIRA ===\n\n")
        for res in responses:
            f.write(f"TEMA: {res['tema']}\n")
            f.write(f"RACIOCÍNIO: {res['think']}\n")
            f.write(f"RESPOSTA: {res['answer']}\n")
            f.write("-" * 50 + "\n")
            
    logger.success("Exame concluído! Relatório salvo em d:\\IA\\trader_exam_results.txt")

if __name__ == "__main__":
    run_finance_exam_v2()
