
import os
import torch
import json
from unsloth import FastLanguageModel
from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments, TrainerCallback
from loguru import logger

# Configurações do Analista Elite
# Escolha o modelo base (Descomente um)
# Opção 1: DeepSeek-R1-8B (Rápido e Leve)
# MODEL_BASE = "unsloth/deepseek-r1-distill-llama-8b-bnb-4bit"
# Opção 2: Mistral-NeMo-12B (Alta precisão sem CoT)
# MODEL_BASE = "unsloth/mistral-nemo-base-2407-bnb-4bit" 
# Opção 3: DeepSeek-R1-14B (O melhor para 12GB VRAM - COM THINK)
MODEL_BASE = "unsloth/deepseek-r1-distill-qwen-14b-bnb-4bit" 

LOCAL_BASE_MODEL = f"d:/IA/models/base_models/{MODEL_BASE.split('/')[-1]}"
MODEL_NAME = LOCAL_BASE_MODEL if os.path.exists(LOCAL_BASE_MODEL) else MODEL_BASE
DATASET_PATH = "d:/IA/data/analyst_training_dataset.jsonl"
OUTPUT_DIR = "d:/IA/models/trained_models/deepseek-analyst-lora"
FINAL_GGUF_DIR = "d:/IA/models/trained_models/deepseek-analyst-v1.gguf"

def train_analyst():
    logger.info("--- INICIANDO FINE-TUNING DO ANALISTA ESTRATÉGICO (UNSLOTH 14B SAFE MODE) ---")
    
    # 1. Carregar Modelo e Tokenizer (Otimizado para RTX 3060 12GB)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = MODEL_NAME,
        max_seq_length = 2048, # Reduzido para o treino caber nos 12GB de VRAM
        load_in_4bit = True,
    )

    # 2. Configurar PEFT (LoRA) - r=16 é o limite seguro para 14B em 12GB
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16, 
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha = 16,
        lora_dropout = 0,
        bias = "none",
    )

    # ... (carregamento de dataset igual) ...

    # 4. Configurar Treinamento (Parametros de Extrema Economia)
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        dataset_text_field = "text",
        max_seq_length = 2048,
        args = TrainingArguments(
            per_device_train_batch_size = 1, # OBRIGATÓRIO 1 para 14B em 12GB
            gradient_accumulation_steps = 8, # Aumentado para manter estabilidade
            warmup_steps = 5,
            max_steps = 60, 
            learning_rate = 5e-5, # Menor para não corromper o modelo grande
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 1,
            output_dir = "outputs_analyst",
            optim = "adamw_8bit", # Essencial para economizar VRAM
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
        ),
    )

    # 5. Executar Treino
    trainer.train()
    
    # 6. Salvar Lora
    logger.info(f"Salvando adaptador LoRA do Analista em: {OUTPUT_DIR}")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    # 7. Exportar para GGUF (Opcional, mas útil para o bridge.py)
    logger.info("Tentando exportar para GGUF Q4_K_M para uso imediato...")
    try:
        model.save_pretrained_gguf(
            "d:/IA/models/trained_models/deepseek-analyst-v1", 
            tokenizer, 
            quantization_method = "q4_k_m"
        )
        logger.success("Exportação GGUF concluída!")
    except Exception as e:
        logger.error(f"Erro ao exportar GGUF: {e}")

    logger.success("FINE-TUNING DO ANALISTA CONCLUÍDO!")

if __name__ == "__main__":
    train_analyst()
