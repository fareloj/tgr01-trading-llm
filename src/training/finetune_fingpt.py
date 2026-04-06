import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    pipeline
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
import os

def finetune():
    """
    Script de Fine-Tuning para o FinGPT (baseado em Llama-3-8B)
    Otimizado para RTX 3060 12GB usando QLoRA.
    """
    model_id = "unsloth/llama-3-8b-instruct-bnb-4bit" # Versão otimizada para download rápido e baixo consumo de VRAM
    dataset_path = r"d:\IA\data\finetune_dataset.json"
    output_dir = r"d:\IA\models\trained_models\fingpt-aggressive-lora"
    
    if not os.path.exists(dataset_path):
        print(f"Dataset não encontrado: {dataset_path}. Execute prepare_dataset.py primeiro.")
        return

    # 1. Configuração de Quantização (4-bit)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, # Mantemos float16 para computação
        bnb_4bit_use_double_quant=True,
    )

    # 2. Carregar Modelo e Tokenizer
    print(f"Carregando modelo base: {model_id}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        dtype=torch.float16
    )
    model.config.use_cache = False # Necessário para treinamento
    model = prepare_model_for_kbit_training(model)

    # RE-FORÇAR FLOAT16 em todos os parâmetros treináveis
    for name, param in model.named_parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float16)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 3. Configuração LoRA
    peft_config = LoraConfig(
        lora_alpha=16,
        lora_dropout=0.1,
        r=64,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"] # Treina todas as camadas lineares
    )
    # NÃO chamamos get_peft_model aqui, deixamos o SFTTrainer cuidar disso

    # 4. Carregar Dataset
    dataset = load_dataset("json", data_files=dataset_path, split="train")

    # 5. Argumentos de Treinamento
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=5, # Aumentado para garantir que chegue no loss alvo
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        optim="paged_adamw_32bit",
        save_steps=25,
        logging_steps=1, # Log a cada passo para monitorar o loss de perto
        learning_rate=2e-4,
        weight_decay=0.001,
        fp16=False, # DESATIVADO para evitar o erro de BFloat16 vs Float16 no Scaler
        bf16=False,
        max_grad_norm=0.3,
        warmup_steps=10,
        lr_scheduler_type="constant",
        report_to="none",
        dataset_text_field="output"
    )

    # 6. Callback para parar no Loss 0.9
    from transformers import TrainerCallback
    class StopAtLossCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is not None and "loss" in logs:
                current_loss = logs["loss"]
                print(f"Passo {state.global_step}: Loss Atual = {current_loss:.4f}")
                if current_loss <= 0.9:
                    print(f"Loss atingiu {current_loss:.4f} (Meta: 0.9). Parando treinamento...")
                    control.should_training_stop = True

    # 7. Inicializar Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        args=training_args,
        callbacks=[StopAtLossCallback()]
    )

    # 8. Treinar
    print("Iniciando treinamento...")
    trainer.train()

    # 9. Salvar Adapter
    print(f"Salvando adapter em: {output_dir}")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Finetuning concluído com sucesso!")

if __name__ == "__main__":
    finetune()
