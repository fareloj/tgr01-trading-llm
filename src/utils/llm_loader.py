import os
import sys
from src.utils.config import settings
try:
    import torch
except Exception:
    torch = None

# Desativa avisos irritantes de bibliotecas de terceiros que não afetam a funcionalidade
os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"
# Força backend cuBLAS (se disponível)
os.environ.setdefault("LLAMA_CUBLAS", "1")

# Adiciona o caminho do CUDA bin ao PATH para o Windows carregar as DLLs
cuda_path = settings.CUDA_PATH
if os.path.exists(cuda_path):
    if cuda_path not in os.environ["PATH"]:
        os.environ["PATH"] = cuda_path + os.pathsep + os.environ["PATH"]
    # No Windows, também é bom adicionar ao sys.path para algumas DLLs
    if cuda_path not in sys.path:
        sys.path.append(cuda_path)
    os.add_dll_directory(cuda_path) if hasattr(os, "add_dll_directory") else None

from llama_cpp import Llama, llama_supports_gpu_offload
from loguru import logger

class LLMLoader:
    def __init__(self, model_path: str = None, n_gpu_layers: int = None, n_ctx: int = None):
        """
        Inicializa o carregador do modelo. Suporta GGUF para Llama, Qwen e DeepSeek.
        Configurações otimizadas para RTX 3060 via Settings.
        """
        self.model_path = model_path or settings.DEEPSEEK_R1_PATH
        self.n_gpu_layers = n_gpu_layers if n_gpu_layers is not None else settings.N_GPU_LAYERS
        self.n_ctx = n_ctx if n_ctx is not None else settings.N_CTX
        self.llm = None
        
        self._llama_gpu_offload_supported = False
        try:
            self._llama_gpu_offload_supported = bool(llama_supports_gpu_offload())
        except Exception:
            self._llama_gpu_offload_supported = False

        self._torch_cuda_available = False
        try:
            self._torch_cuda_available = bool(torch is not None and torch.cuda.is_available())
        except Exception:
            self._torch_cuda_available = False

        self._can_try_gpu = self._llama_gpu_offload_supported or self._torch_cuda_available
        logger.info(
            f"LLMLoader: GPU offload suportado={self._llama_gpu_offload_supported} | "
            f"torch.cuda={self._torch_cuda_available} | pode_tentar_gpu={self._can_try_gpu}"
        )

    def _get_free_vram_mb(self):
        if not self._torch_cuda_available:
            return None
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            return free_b / (1024 * 1024)
        except Exception:
            return None

    def _build_gpu_layer_candidates(self, desired_layers: int):
        free_vram = self._get_free_vram_mb()
        # Se temos CUDA, queremos usar GPU!
        if self._can_try_gpu:
            candidates = [desired_layers, 35, 28, 20, 12, 0]
        else:
            candidates = [0]

        if free_vram is not None:
            if free_vram < 1200:
                candidates = [0]
            elif free_vram < 2000:
                candidates = [12, 0]
            elif free_vram < 3000:
                candidates = [20, 12, 0]
            elif free_vram < 4500:
                candidates = [28, 20, 12, 0]
            else:
                candidates = [desired_layers, 28, 20, 12, 0]

        uniq = []
        seen = set()
        for c in candidates:
            c = int(max(0, c))
            if c not in seen:
                uniq.append(c)
                seen.add(c)
        return uniq

    def unload(self):
        """Descarrega o modelo da memória e GPU com limpeza ultra-agressiva de VRAM."""
        if self.llm is not None:
            logger.info(f"Descarregando modelo: {os.path.basename(self.model_path)}")
            # Deleta a instância do Llama-cpp (o garbage collector cuidará do resto)
            # Mas chamamos explicitamente o close se disponível para liberar recursos C
            if hasattr(self.llm, 'close'):
                self.llm.close()
            
            del self.llm
            self.llm = None
            
            # Limpeza de sistema e GPU
            import gc
            gc.collect()
            gc.collect() # Segunda passagem para garantir referências circulares
            
            if torch is not None and torch.cuda.is_available():
                with torch.cuda.device(0):
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                    torch.cuda.synchronize()
            
            logger.success("VRAM Limpa. Pronto para o próximo modelo da Tríade.")

    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 2048):
        """Gera resposta do modelo com extração de tags <think> se presentes."""
        if self.llm is None:
            self.load()
        
        try:
            # Parâmetros otimizados para evitar preguiça e repetições
            output = self.llm(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.9,
                repeat_penalty=1.1, # Evita loops
                stop=["<|eot_id|>", "<|end_header_id|>", "</s>", "<|im_end|>", "<|end_of_text|>", "###"],
                echo=False
            )
            
            full_text = output["choices"][0]["text"]
            logger.debug(f"LLM Raw Output: {full_text}")
            
            # Tenta extrair o bloco <think> se o modelo for um R1/Reasoning
            think_content = ""
            final_answer = full_text
            
            # Normaliza as tags de pensamento para simplificar a extração
            normalized_text = full_text.replace("<|think|>", "<think>").replace("</|think|>", "</think>")
            
            # 1. Caso a tag <think> esteja na resposta (Modelo gerou a tag)
            if "<think>" in normalized_text:
                if "</think>" in normalized_text:
                    parts = normalized_text.split("</think>", 1)
                    think_content = parts[0].replace("<think>", "").strip()
                    final_answer = parts[1].strip()
                else:
                    # Se abriu mas não fechou, pega tudo como think por segurança
                    think_content = normalized_text.replace("<think>", "").strip()
                    final_answer = ""
            
            # 2. Caso o prompt tenha terminado com <think> (Injetado pelo TradingAgent)
            # e a resposta seja apenas a continuação
            elif "[SALDO]" in full_text or "[ANÁLISE]" in full_text:
                if "[CONCLUSÃO]" in full_text:
                    parts = full_text.split("[CONCLUSÃO]", 1)
                    think_content = parts[0].strip()
                    final_answer = "[CONCLUSÃO] " + parts[1].strip()
                else:
                    think_content = full_text.strip()
                    final_answer = ""
            
            return {
                "think": think_content,
                "answer": final_answer,
                "usage": output["usage"]
            }
        except Exception as e:
            logger.error(f"Erro na geração do LLM: {e}")
            return {"think": "", "answer": f"Erro: {str(e)}", "usage": {}}

    def load(self):
        """Carrega o modelo na memória/GPU com checagem de segurança."""
        if not os.path.exists(self.model_path):
            logger.error(f"Modelo não encontrado em: {self.model_path}")
            raise FileNotFoundError(f"Modelo not found at: {self.model_path}")

        # Checagem de tamanho para evitar travamento total do PC
        file_size_gb = os.path.getsize(self.model_path) / (1024**3)
        
        # Ajuste inteligente de camadas para 12GB VRAM (RTX 3060)
        # Modelos 8B (4-5GB) -> 33 camadas (Todas na GPU)
        # Modelos 12B (7-9GB) -> ~40 camadas (Quase todas na GPU)
        # Modelos 14B (9-11GB) -> ~48 camadas (Limite da GPU)
        actual_layers = self.n_gpu_layers
        # Ordem: faixa maior primeiro (>13 GB nunca era alcançada quando >10 vinha antes).
        if file_size_gb > 13:
            logger.warning(f"AVISO CRÍTICO: O modelo {os.path.basename(self.model_path)} tem {file_size_gb:.1f}GB.")
            logger.warning("Isso VAI estourar sua RAM de 16GB e travar o PC.")
            actual_layers = min(actual_layers, 32)
        elif file_size_gb > 10:
            # Sobrar VRAM para KV Cache em 12GB (RTX 3060)
            actual_layers = min(actual_layers, 35)
            logger.warning(f"Modelo grande ({file_size_gb:.1f}GB). Limitando n_gpu_layers para {actual_layers} para evitar crash.")

        ctx_candidates = [int(self.n_ctx), 4096, 2048]
        ctx_seen = set()
        ctx_candidates = [c for c in ctx_candidates if c > 0 and (c not in ctx_seen and not ctx_seen.add(c))]

        last_error = None
        for ctx in ctx_candidates:
            gpu_candidates = self._build_gpu_layer_candidates(actual_layers)
            for layers in gpu_candidates:
                try:
                    logger.info(f"Carregando modelo de: {self.model_path} (n_gpu_layers={layers}, n_ctx={ctx})")
                    # Parâmetros de carregamento otimizados para v0.3.x e RTX 3060
                    self.llm = Llama(
                        model_path=str(self.model_path), # Garante que o caminho seja string
                        n_gpu_layers=layers,
                        n_ctx=ctx,
                        n_batch=settings.N_BATCH,
                        n_threads=max(1, os.cpu_count() - 1),
                        verbose=False,
                        # Desativamos VMM e outras features que podem conflitar com drivers novos no Windows
                        use_mmap=True,
                        use_mlock=False
                    )
                    self.n_ctx = ctx
                    if layers > 0:
                        logger.success(f"Modelo {os.path.basename(self.model_path)} carregado com offload na GPU (n_gpu_layers={layers}, n_ctx={ctx}).")
                    else:
                        logger.success(f"Modelo {os.path.basename(self.model_path)} carregado em CPU (n_gpu_layers=0, n_ctx={ctx}).")
                    return self.llm
                except Exception as e:
                    last_error = e
                    try:
                        msg = str(e)
                    except Exception:
                        msg = ""
                    logger.warning(f"Tentativa falhou (n_gpu_layers={layers}, n_ctx={ctx}): {msg}")
                    self.llm = None
                    self.unload()

        logger.error(f"Falha crítica ao carregar modelo após fallback: {last_error}")
        raise last_error

if __name__ == "__main__":
    # Teste rápido com o modelo atual
    loader = LLMLoader()
    try:
        loader.load()
        print("Loader pronto para novos modelos.")
    except Exception as e:
        print(f"Erro no teste: {e}")
