import os
import sys

# Adiciona a raiz do projeto ao sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from src.rag.rag_engine import RAGManager

def index_elite_knowledge():
    """Indexa a base de conhecimento de Elite no RAG."""
    rag = RAGManager()
    kb_path = os.path.join(BASE_DIR, "data", "knowledge_base")
    reports_path = os.path.join(BASE_DIR, "data", "reports")
    
    print(f"--- ATUALIZANDO VECTORSTORE DE ELITE ---")
    
    # Limpa a base antiga se quisermos um refresh total ou carrega se quisermos incremental
    # Como as fontes mudaram, vamos fazer um rebuild para garantir consistência
    
    print(f"Lendo de: {kb_path}")
    rag.add_documents(kb_path, ticker="GERAL", category="crypto")
    
    print(f"Lendo de: {reports_path}")
    rag.add_documents(reports_path, ticker="MERCADO", category="stock")
    
    print("Sucesso! O cérebro do TGR-01 agora está atualizado com as novas fontes de Elite e Relatórios.")

if __name__ == "__main__":
    index_elite_knowledge()
