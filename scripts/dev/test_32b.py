from llama_cpp import Llama
import os

model_path = r"d:\IA\models\GGUF\deepseek-r1-distill-qwen-32b-q4_k_m.gguf" # Este ainda está na pasta GGUF original
print(f"Checking if file exists: {os.path.exists(model_path)}")

try:
    print("Attempting to load DeepSeek 32B with GPU...")
    # Seta n_gpu_layers=30 para caber nos 12GB de VRAM
    llm = Llama(model_path=model_path, n_gpu_layers=30, verbose=True)
    print("Success! DeepSeek 32B loaded with GPU.")
except Exception as e:
    print(f"Failed to load DeepSeek 32B: {e}")
