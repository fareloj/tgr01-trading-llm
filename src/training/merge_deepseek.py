
import os
import torch
from unsloth import FastLanguageModel
from loguru import logger

def merge_and_save_gguf():
    """
    Realiza o merge do LoRA adapter com o modelo base e salva em formato GGUF (Q8_0).
    Isso permite que a interface Electron use o modelo treinado.
    """
    model_path = r"d:\IA\models\base_models\DeepSeek-R1-Distill-Llama-8B-bnb-4bit"
    adapter_path = r"d:\IA\models\trained_models\deepseek-trader-lora"
    output_path = r"d:\IA\models\trained_models\DeepSeek-R1-8B-Trader-Elite.gguf"

    logger.info("Iniciando Merge do DeepSeek Trader para GGUF...")

    if not os.path.exists(adapter_path):
        logger.error(f"Adapter não encontrado: {adapter_path}")
        return

    # 1. Carregar Modelo e Adapter via Unsloth
    logger.info("Carregando modelo e adapter...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = adapter_path, # Carrega o adapter diretamente
        max_seq_length = 2048,
        load_in_4bit = True,
    )

    # 2. Salvar como GGUF (Modo Q8_0 para máxima precisão no trading)
    # Nota: O Unsloth faz o merge e a conversão automaticamente
    logger.info(f"Convertendo e salvando em {output_path}...")
    try:
        model.save_pretrained_gguf(
            r"d:\IA\models\trained_models", 
            tokenizer, 
            quantization_method = "q8_0" # Q8_0 é o melhor compromisso entre precisão e VRAM para o 8B
        )
        
        # O Unsloth salva com um nome padrão, vamos renomear se necessário
        # Geralmente ele salva como 'unsloth.Q8_0.gguf'
        default_name = os.path.join(r"d:\IA\models\trained_models", "unsloth.Q8_0.gguf")
        if os.path.exists(default_name):
            os.rename(default_name, output_path)
            
        logger.success(f"Modelo GGUF criado com sucesso: {output_path}")
    except Exception as e:
        logger.error(f"Erro no merge: {e}")

if __name__ == "__main__":
    merge_and_save_gguf()
