import llama_cpp
import os

print(f"Llama-cpp-python version: {llama_cpp.__version__}")
try:
    # Tenta carregar as funções de baixo nível para ver se o suporte CUDA está presente
    from llama_cpp import llama_cpp as backend
    
    # Verifica se há dispositivos CUDA disponíveis através do backend
    # Nota: Em versões recentes, isso pode variar, mas vamos tentar instanciar um modelo mínimo
    print("Tentando detectar suporte CUDA...")
    
    # Se o llama-cpp foi compilado com CUDA, o log do Llama(verbose=True) mostrará ggml_cuda
    # Vamos apenas checar se a flag de compilação parece estar ativa internamente
    # Ou melhor, rodar um teste de carga rápido com 1 camada
    model_path = r"d:\IA\models\trained_models\DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf"
    if os.path.exists(model_path):
        llm = llama_cpp.Llama(model_path=model_path, n_gpu_layers=99, verbose=True)
        print("\nVerifique nos logs acima se aparece 'ggml_cuda_init' ou similar e se todas as camadas foram offloaded.")
    else:
        print(f"Modelo não encontrado para teste: {model_path}")
        
except Exception as e:
    print(f"Erro ao verificar suporte: {e}")
