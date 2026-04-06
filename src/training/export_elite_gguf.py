
import os
from unsloth import FastLanguageModel
import torch
from loguru import logger

# Configurações de Elite para RTX 3060 (12GB)
MODEL_NAME = "unsloth/deepseek-r1-distill-llama-8b-bnb-4bit"
LORA_PATH = "d:/IA/models/trained_models/deepseek-v2-expert-lora"
EXPORT_PATH = "d:/IA/models/trained_models/DeepSeek-R1-Elite-V2-Q8_0"

def export_to_gguf():
    logger.info("--- INICIANDO MERGE E EXPORTAÇÃO GGUF Q8_0 ---")
    
    # 1. Carrega o modelo base e o adaptador LoRA
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = LORA_PATH, # Carrega direto da pasta onde salvamos o LoRA
        max_seq_length = 2048,
        load_in_4bit = True,
    )
    
    logger.info("Modelo e LoRA carregados. Iniciando salvamento em GGUF...")
    
    # 2. Exporta para GGUF (Usando Q8_0 para precisão máxima em 12GB)
    # O Unsloth faz o merge e a quantização em um único passo otimizado
    model.save_pretrained_gguf(
        EXPORT_PATH, 
        tokenizer, 
        quantization_method = "q8_0"
    )
    
    logger.success(f"--- EXPORTAÇÃO CONCLUÍDA! ---")
    logger.info(f"O novo cérebro de elite está em: {EXPORT_PATH}")
    logger.info("Agora você pode carregar este arquivo na interface TGR-01.")

if __name__ == "__main__":
    export_to_gguf()
