
import os
import torch
import shutil
import glob
import gc
from unsloth import FastLanguageModel
from loguru import logger

def merge_expert_q6():
    """
    Realiza o merge do adapter 'Expert' com o modelo base ORIGINAL (16-bit)
    para gerar um GGUF Q6_K de alta fidelidade.
    """
    # IMPORTANTE: Usamos o modelo 16-bit original para um merge limpo
    # A versão bnb-4bit causa erros na conversão GGUF
    model_path = "unsloth/deepseek-r1-distill-llama-8b" 
    adapter_path = r"d:\IA\models\trained_models\deepseek-trader-expert-lora"
    output_dir = r"d:\IA\models\trained_models"

    model_export_dir = os.path.join(output_dir, "deepseek-v1-expert-temp")
    final_name = "DeepSeek-R1-8B-Expert-Q6_K.gguf"

    logger.info("--- INICIANDO OPERAÇÃO MERGE ELITE (BASE 16-BIT) ---")

    # 0. Preparação de ambiente
    project_root = r"D:\IA"
    os.makedirs(project_root, exist_ok=True)
    os.environ["UNSLOTH_CACHE_DIR"] = os.path.join(project_root, "unsloth_cache")
    os.environ["HF_HOME"] = os.path.join(project_root, "hf_cache")
    
    # Desativa Triton para evitar erros de permissão/otimização no Windows durante o merge
    os.environ["UNSLOTH_DISABLE_TRITON"] = "1"

    os.chdir(project_root)

    if not os.path.exists(adapter_path):
        logger.error(f"Adapter Expert não encontrado em: {adapter_path}")
        return

    # 1. Carregar Modelo Base 16-bit + Adapter
    logger.info("Carregando base 16-bit (Pode demorar o download)...")
    try:
        # Carregamos explicitamente a base 16-bit para evitar o erro do 4-bit
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name = "unsloth/deepseek-r1-distill-llama-8b",
            max_seq_length = 2048,
            load_in_4bit = False, # CARGA EM 16-BIT PARA MERGE PERFEITO
        )
        
        # Carregamos os pesos do treinamento de Elite (LoRA) por cima
        logger.info(f"Aplicando conhecimentos de Elite do adapter: {adapter_path}")
        model.load_adapter(adapter_path)

    except Exception as e:
        logger.warning(f"Falha ao carregar base 16-bit: {e}")
        logger.info("Tentando alternativa 'forced_merged_4bit' com base local...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name = adapter_path,
            max_seq_length = 2048,
            load_in_4bit = True, 
        )

    # 2. Salvar como GGUF Q6_K
    logger.info(f"Iniciando Fusão e Quantização Q6_K (Sweet Spot)...")
    
    gc.collect()
    torch.cuda.empty_cache()

    try:
        # Se carregamos em 4-bit na fallback, precisamos do forced_merged_4bit
        save_method = "merged_16bit" if not model.config.quantization_config else "forced_merged_4bit"
        
        model.save_pretrained_gguf(
            output_dir, 
            tokenizer, 
            quantization_method = "q6_k",
            # save_method = save_method # Unsloth detecta automaticamente, mas vamos deixar limpo
        )
        
        import glob
        # O Unsloth costuma salvar na pasta output_dir com um nome padrão
        gguf_files = glob.glob(os.path.join(output_dir, "*Q6_K.gguf"))
        target_path = os.path.join(output_dir, final_name)
        
        if gguf_files:
            if os.path.abspath(gguf_files[0]) != os.path.abspath(target_path):
                if os.path.exists(target_path):
                    os.remove(target_path)
                os.rename(gguf_files[0], target_path)
            logger.success(f"MISSÃO CUMPRIDA: Modelo Expert criado em {target_path}")
        else:
            logger.warning("O arquivo GGUF não foi encontrado na pasta principal.")
            
    except Exception as e:
        logger.error(f"ERRO CRÍTICO NO MERGE: {e}")
        logger.error("Dica: Verifique se o drive D: tem espaço e se a RAM está livre!")

if __name__ == "__main__":
    merge_expert_q6()
