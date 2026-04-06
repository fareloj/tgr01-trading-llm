from llama_cpp import Llama
import os

model_path = r"d:\IA\models\trained_models\DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf"
print(f"Checking if file exists: {os.path.exists(model_path)}")

try:
    print("Attempting to load DeepSeek 8B with GPU...")
    llm = Llama(model_path=model_path, n_gpu_layers=-1, verbose=True)
    print("Success! DeepSeek 8B loaded with GPU.")
except Exception as e:
    print(f"Failed to load DeepSeek 8B: {e}")
