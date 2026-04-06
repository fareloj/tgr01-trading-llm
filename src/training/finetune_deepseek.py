
import os
import torch
import json
from unsloth import FastLanguageModel
from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments, TrainerCallback
from loguru import logger

# Configurações de Elite
MODEL_NAME = "unsloth/deepseek-r1-distill-llama-8b-bnb-4bit"
DATASET_PATH = "d:/IA/data/training_gold_set.jsonl"
ELITE_WISDOM_PATH = "d:/IA/data/elite_wisdom_dataset.jsonl"
OUTPUT_DIR = "d:/IA/models/trained_models/deepseek-v2-expert-lora"
TARGET_LOSS = 0.1 # Nosso "Stop Loss" do treinamento para evitar Overfitting

class StopLossCallback(TrainerCallback):
    """Para o treinamento se o Loss atingir o alvo de 0.1 (Elite Strategy)."""
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            current_loss = logs["loss"]
            if current_loss <= TARGET_LOSS:
                logger.success(f"--- STOP LOSS ATINGIDO! Loss: {current_loss:.4f} ---")
                logger.info("SALVANDO O MODELO IMEDIATAMENTE...")
                
                # Força a parada e o salvamento imediato
                control.should_training_stop = True
                control.should_save = True
                
                # Injeta uma flag no estado para sabermos que paramos por causa do loss
                state.stopped_by_loss = True

def prepare_dataset():
    """Prepara o dataset combinando história, gírias e táticas institucionais."""
    raw_data = []
    
    # 1. Carrega dados das operações reais (Gold Set)
    if os.path.exists(DATASET_PATH):
        with open(DATASET_PATH, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    raw_data.append(json.loads(line))
                except: continue
    
    # 2. Carrega o novo conhecimento de Elite (SMC, Wyckoff, ICT)
    if os.path.exists(ELITE_WISDOM_PATH):
        with open(ELITE_WISDOM_PATH, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    raw_data.append(json.loads(line))
                except: continue
    
    # Formata para o Unsloth (DeepSeek-R1 Distill Format)
    formatted_data = []
    for item in raw_data:
        # Pega a instrução (user) e a resposta (assistant)
        user_input = item.get('instruction', item.get('prompt', 'Analise o ativo'))
        assistant_output = item.get('response', item.get('analysis', item.get('completion', '')))
        
        # Injeta o sistema de Elite
        prompt = f"""<|start_header_id|>system<|end_header_id|>
Você é o TGR-01, um Trader de Elite especializado em Smart Money Concepts (SMC), Wyckoff e ICT. Suas regras: Identificar liquidez, seguir as baleias e usar o Critério de Kelly agressivo.<|eot_id|><|start_header_id|>user<|end_header_id|>
{user_input}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
{assistant_output}<|eot_id|>"""
        formatted_data.append({"text": prompt})
    
    logger.info(f"Dataset preparado com {len(formatted_data)} exemplos de elite.")
    return Dataset.from_list(formatted_data)

def train():
    logger.info("--- INICIANDO FINE-TUNING ELITE V2 (CONHECIMENTO INSTITUCIONAL) ---")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = MODEL_NAME,
        max_seq_length = 2048,
        load_in_4bit = True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r = 16,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha = 16,
        lora_dropout = 0,
        bias = "none",
    )

    dataset = prepare_dataset()

    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        dataset_text_field = "text",
        max_seq_length = 2048,
        callbacks = [StopLossCallback()], # Injeta o "Stop Loss" de treino
        args = TrainingArguments(
            per_device_train_batch_size = 1, # Reduzido para 1 para economizar VRAM
            gradient_accumulation_steps = 8, # Aumentado para manter o batch size efetivo (1*8=8)
            warmup_steps = 5,
            max_steps = 60, 
            learning_rate = 2e-4,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 1,
            output_dir = "outputs",
            optim = "adamw_8bit", # Garante otimizador 8-bit
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
        ),
    )

    trainer.train()
    
    # Se paramos pelo Stop Loss, avisamos com destaque
    if hasattr(trainer.state, 'stopped_by_loss') and trainer.state.stopped_by_loss:
        logger.success(f"--- TREINAMENTO FINALIZADO POR ALVO DE LOSS (0.1) ---")
    
    logger.info(f"Salvando cérebro de elite em: {OUTPUT_DIR}")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    # Também salvamos em formato GGUF se possível para uso imediato no bridge.py
    # (Opcional, mas recomendado para o fluxo TGR-01)
    logger.info("DICA: Para usar este novo cérebro, você deve converter para GGUF ou usar o adaptador LoRA.")
    logger.success("TREINAMENTO CONCLUÍDO COM SUCESSO!")

if __name__ == "__main__":
    train()
