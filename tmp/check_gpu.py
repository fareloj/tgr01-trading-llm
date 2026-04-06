import os
import sys
import json

try:
    import llama_cpp
    import torch
    
    res = {
        "llama_cpp_version": getattr(llama_cpp, "__version__", "unknown"),
        "llama_gpu_supported": llama_cpp.llama_supports_gpu_offload(),
        "torch_cuda_available": torch.cuda.is_available(),
        "cuda_path_exists": os.path.exists(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin"),
    }
    if torch.cuda.is_available():
        res["gpu_name"] = torch.cuda.get_device_name(0)
        res["vram_free"], res["vram_total"] = torch.cuda.mem_get_info()
    
    print(json.dumps(res, indent=4))
except Exception as e:
    print(json.dumps({"error": str(e)}, indent=4))
