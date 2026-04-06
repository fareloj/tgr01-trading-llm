import os
import subprocess
import sys

# 1. Caminhos importantes
msvc_path = r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.50.35717\bin\Hostx64\x64"
cuda_path = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin"

# 2. Atualizar PATH temporariamente
os.environ["PATH"] = msvc_path + os.pathsep + cuda_path + os.pathsep + os.environ["PATH"]

# 3. Configurar argumentos do CMAKE para CUDA no Windows
os.environ["CMAKE_ARGS"] = "-DGGML_CUDA=on -DCMAKE_GENERATOR=Ninja"
os.environ["FORCE_CMAKE"] = "1"

print("Iniciando instalação do llama-cpp-python com suporte a GPU...")
print(f"PATH atualizado: {os.environ['PATH'][:200]}...")

try:
    # Tenta instalar via pip
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "llama-cpp-python", 
        "--upgrade", "--force-reinstall", "--no-cache-dir", "--verbose"
    ])
    print("\nInstalação concluída com sucesso!")
except subprocess.CalledProcessError as e:
    print(f"\nErro na instalação: {e}")
    sys.exit(1)
