import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

def chat_with_fingpt():
    """
    Inicia um chat via terminal para conversar com o modelo FinGPT treinado.
    Carrega o modelo base e aplica o adapter LoRA que acabamos de treinar.
    """
    base_model_id = "unsloth/llama-3-8b-instruct-bnb-4bit"
    adapter_path = r"d:\IA\models\trained_models\fingpt-aggressive-lora"
    
    print("--- INICIANDO CHAT COM FINGPT TREINADO ---")
    print(f"Carregando modelo base ({base_model_id})...")
    
    # Carregar Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    
    # Carregar Modelo Base
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # Aplicar o Adapter que treinamos
    print(f"Aplicando adapter de: {adapter_path}...")
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    
    print("\n--- CHAT ATIVO ---")
    print("Digite 'sair' para encerrar.")
    
    while True:
        user_input = input("\nVocê: ")
        if user_input.lower() in ["sair", "exit", "quit"]:
            break
            
        # Formatar o prompt no estilo Llama-3-Instruct
        prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nVocê é um Trader de Elite brasileiro, especialista em investimentos agressivos e análise técnica. Responda sempre em Português Brasileiro.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_input}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        
        print("\nFinGPT: ", end="", flush=True)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
            
            # Decodificar apenas a parte nova gerada
            response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
            print(response.strip())

if __name__ == "__main__":
    chat_with_fingpt()
