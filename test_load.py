
from llama_cpp import Llama
import os

model_path = r"d:\IA\models\trained_models\DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf"
print(f"Tentando carregar: {model_path}")
print(f"Tamanho do arquivo: {os.path.getsize(model_path) / (1024**3):.2f} GB")

try:
    llm = Llama(
        model_path=model_path,
        n_gpu_layers=0, # Testa primeiro na CPU para descartar erro de VRAM
        verbose=True
    )
    print("Sucesso ao carregar na CPU!")
except Exception as e:
    print(f"Erro ao carregar: {e}")
