import torch
# Patch para evitar erros de dtypes (int1 a int7) em versões específicas do Windows/Torch
for i in range(1, 8):
    dtype = f"int{i}"
    if not hasattr(torch, dtype):
        setattr(torch, dtype, torch.int8)

from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig
import os

def finetune_qwen():
    """
    Script de Fine-Tuning para o Qwen-2.5-14B-Instruct usando Unsloth.
    Otimizado para RTX 3060 12GB (2x mais rápido, 70% menos memory).
    Focado em Criptomoedas (Bitcoin, Ethereum e Altcoins).
    """
    import torch
    torch.cuda.empty_cache() # Limpa o cache da GPU antes de começar
    
    model_id = r"d:\IA\models\base_models\qwen2.5-14b-bnb-4bit" 
    dataset_path = r"d:\IA\data\finetune_dataset.json" 
    output_dir = r"d:\IA\models\trained_models\qwen-crypto-trader-lora"
    
    if not os.path.exists(dataset_path):
        print(f"Dataset não encontrado: {dataset_path}. Execute prepare_dataset.py primeiro.")
        return

    # 1. Carregar Modelo e Tokenizer via Unsloth
    print(f"Carregando modelo via Unsloth: {model_id}...")
    # Reduzindo max_seq_length para economizar VRAM no carregamento
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_id,
        max_seq_length = 512, 
        dtype = None,
        load_in_4bit = True,
        # device_map = "auto" # Unsloth já gerencia isso
    )

    # 2. Adicionar Adaptadores LoRA otimizados (Rank reduzido para 14B na 3060)
    model = FastLanguageModel.get_peft_model(
        model,
        r = 8, 
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 16,
        lora_dropout = 0,
        bias = "none",
        use_gradient_checkpointing = "unsloth",
        random_state = 3407,
    )

    # 3. Carregar Dataset
    dataset = load_dataset("json", data_files=dataset_path, split="train")

    # 4. Argumentos de Treinamento
    training_args = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        max_steps=100, # Aumentado, pois o callback vai parar no loss certo
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        report_to="none",
        dataset_text_field="output",
    )

    # 5. Callback para parar no Loss 0.9
    from transformers import TrainerCallback
    class StopAtLossCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is not None and "loss" in logs:
                current_loss = logs["loss"]
                print(f"Qwen Passo {state.global_step}: Loss Atual = {current_loss:.4f}")
                if current_loss <= 0.9:
                    print(f"Loss atingiu {current_loss:.4f} (Meta: 0.9). Parando treinamento...")
                    control.should_training_stop = True

    # 6. Inicializar Trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="output",
        max_seq_length=1024,
        args=training_args,
        callbacks=[StopAtLossCallback()]
    )

    # 6. Treinar
    print("Iniciando treinamento ultra-rápido com Unsloth...")
    trainer.train()

    # 7. Salvar
    print(f"Salvando Qwen Adapter em: {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Fine-tuning do Qwen concluído com sucesso!")

if __name__ == "__main__":
    finetune_qwen()

if __name__ == "__main__":
    finetune_qwen()
