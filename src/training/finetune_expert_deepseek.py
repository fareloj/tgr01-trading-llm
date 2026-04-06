
import os
import torch
from datasets import load_dataset
from transformers import TrainingArguments
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig
from loguru import logger

def finetune_expert_deepseek():
    """
    Fine-Tuning de Patente de Trader de Elite para o DeepSeek-R1-8B.
    Focado em Gestão de Risco e Psicologia de Mercado.
    Estratégia Anti-Overfitting: Low Rank (r=8) e Dropout.
    """
    model_path = r"d:\IA\models\base_models\DeepSeek-R1-Distill-Llama-8B-bnb-4bit"
    dataset_path = r"d:\IA\data\expert_trader_dataset.json"
    output_dir = r"d:\IA\models\trained_models\deepseek-trader-expert-lora"
    
    logger.info("Iniciando Fine-Tuning de Patente de Elite (Anti-Overfitting)...")

    if not os.path.exists(dataset_path):
        logger.error(f"Dataset não encontrado: {dataset_path}")
        return

    # 1. Carregar Modelo e Tokenizer via Unsloth
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_path,
        max_seq_length = 2048,
        load_in_4bit = True,
        device_map = "auto",
    )

    # 2. Adicionar LoRA (Estratégia Anti-Overfitting)
    model = FastLanguageModel.get_peft_model(
        model,
        r = 8, # Rank menor (8 em vez de 16) para evitar overfitting
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 16,
        lora_dropout = 0.1, # Dropout ativado para forçar o modelo a generalizar melhor
        bias = "none",
        use_gradient_checkpointing = "unsloth",
        random_state = 3407,
    )

    # 3. Carregar Dataset
    dataset = load_dataset("json", data_files=dataset_path, split="train")

    # 4. Configuração de Treinamento
    training_args = SFTConfig(
        output_dir = output_dir,
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 2,
        max_steps = 40, # Poucos passos focados em qualidade
        learning_rate = 1e-4, # Taxa de aprendizado menor para não "quebrar" o conhecimento base
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.05, # Weight decay maior para regularização
        lr_scheduler_type = "cosine", # Cosine decay para um final suave
        seed = 3407,
        dataset_text_field = "output",
        max_seq_length = 2048,
        report_to = "none",
    )

    # 5. Inicializar Trainer
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        dataset_text_field = "output",
        max_seq_length = 2048,
        args = training_args,
    )

    # 6. Treinar
    logger.info("Treinando cérebro de Patente de Elite...")
    trainer.train()

    # 7. Salvar Adapter (LoRA)
    logger.info(f"Salvando resultados em {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.success("Upgrade de Patente de Elite concluído!")

if __name__ == "__main__":
    finetune_expert_deepseek()
