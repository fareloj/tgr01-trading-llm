import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    TrainerCallback
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from loguru import logger

# Configurações para a RTX 3060 12GB
# Usando uma versão aberta do Llama 3 que não requer aprovação manual para o treino
MODEL_ID = "unsloth/llama-3-8b-instruct-bnb-4bit" 
DATASET_PATH = "data/train_dataset.jsonl"
OUTPUT_DIR = "models/llama3-b3-lora"

class StopAtLossCallback(TrainerCallback):
    """
    Callback que interrompe o treinamento quando o loss atinge um valor alvo.
    """
    def __init__(self, target_loss: float = 0.9):
        self.target_loss = target_loss

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and "loss" in logs:
            current_loss = logs["loss"]
            if current_loss <= self.target_loss:
                logger.info(f"Meta de loss ({self.target_loss}) atingida! Interrompendo treino...")
                control.should_training_stop = True
                control.should_save = True

def train():
    logger.info("Iniciando processo de Fine-Tuning (QLoRA)...")

    # 1. Configuração de Quantização (4-bit para economizar VRAM)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # 2. Carregar Tokenizer e Modelo
    logger.info(f"Carregando modelo base: {MODEL_ID}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
    except Exception as e:
        logger.error(f"Erro ao carregar modelo. Certifique-se de estar logado no HF: {e}")
        return

    # 3. Preparar modelo para treino de baixa precisão
    model = prepare_model_for_kbit_training(model)

    # 4. Configuração do LoRA
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 5. Carregar e formatar o Dataset
    logger.info("Carregando dataset...")
    dataset = load_dataset("json", data_files=DATASET_PATH, split="train")

    def format_instruction(sample):
        return f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{sample['instruction']}\n{sample['input']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{sample['output']}<|eot_id|>"

    def tokenize_function(sample):
        text = format_instruction(sample)
        return tokenizer(text, truncation=True, max_length=512, padding="max_length")

    tokenized_dataset = dataset.map(tokenize_function, remove_columns=dataset.column_names)

    # 6. Argumentos de Treino (Otimizados para RTX 3060)
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1, # Batch pequeno para VRAM
        gradient_accumulation_steps=4, # Simula batch de 4
        learning_rate=2e-4,
        logging_steps=10,
        num_train_epochs=1,
        save_steps=100,
        fp16=True, # Mixed precision
        optim="paged_adamw_32bit", # Economiza VRAM
        report_to="none"
    )

    # 7. Iniciar Trainer com o Callback de parada automática
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        callbacks=[StopAtLossCallback(target_loss=0.9)]
    )

    logger.info("Iniciando treinamento efetivo...")
    model.config.use_cache = False  # Necessário para treino
    trainer.train()

    # 8. Salvar o Adaptador LoRA final
    logger.success(f"Treino concluído! Salvando em {OUTPUT_DIR}")
    trainer.model.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    train()
