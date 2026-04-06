import os
import time
from typing import List
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader
from loguru import logger

class RAGManager:
    """
    Gerencia a base de conhecimento (RAG) para o sistema de investimentos.
    Implementa filtragem por metadados, decay de tempo e re-ranking.
    """
    
    def __init__(self, 
                 model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                 persist_directory: str = "data/vectorstore"):
        self.persist_directory = persist_directory
        logger.info(f"Inicializando embeddings com o modelo: {model_name}")
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=120,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        self.vector_store = None

    def add_documents(self, directory_path: str, ticker: str = None, category: str = "stock"):
        """
        Adiciona documentos com metadados de ticker, timestamp e categoria (crypto/stock).
        """
        if not os.path.exists(directory_path):
            os.makedirs(directory_path)
            return

        loader = DirectoryLoader(directory_path, glob="**/*.txt", loader_cls=lambda p: TextLoader(p, encoding="utf-8"))
        docs = loader.load()
        
        if not docs: return

        # Adiciona metadados estratégicos
        for doc in docs:
            doc.metadata["ticker"] = ticker.upper() if ticker else "GERAL"
            doc.metadata["category"] = category.lower() # "crypto" ou "stock"
            doc.metadata["timestamp"] = time.time()
            doc.metadata["date_str"] = time.strftime('%Y-%m-%d %H:%M:%S')

        chunks = self.text_splitter.split_documents(docs)
        
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vector_store.add_documents(chunks)
            
        self.vector_store.save_local(self.persist_directory)
        logger.success(f"Documentos para {ticker or 'GERAL'} adicionados com metadados.")

    def load_vector_store(self):
        """Carrega a base vetorial do disco."""
        if os.path.exists(os.path.join(self.persist_directory, "index.faiss")):
            self.vector_store = FAISS.load_local(
                self.persist_directory, 
                self.embeddings, 
                allow_dangerous_deserialization=True
            )
        else:
            # Silencioso: Não emite erro se a base estiver vazia, apenas aguarda novos dados
            pass

    def search(self, query: str, k: int = 5, ticker: str = None, category: str = None):
        """
        Busca Híbrida: Vetorial + Filtro de Metadados (Category) + Re-ranking por Recência e Ticker.
        """
        if self.vector_store is None:
            self.load_vector_store()
            
        if not self.vector_store: return []

        # 1. Busca inicial ampliada
        search_k = k * 10
        docs_and_scores = self.vector_store.similarity_search_with_relevance_scores(query, k=search_k)
        
        scored_docs = []
        current_time = time.time()

        for doc, vector_score in docs_and_scores:
            final_score = vector_score
            doc_ticker = doc.metadata.get("ticker", "GERAL")
            doc_category = doc.metadata.get("category", "stock")
            doc_timestamp = doc.metadata.get("timestamp", 0)

            # 2. FILTRAGEM POR CATEGORIA (Arquitetura de Elite)
            if category and doc_category != category.lower():
                final_score -= 2.0 # Penalidade massiva para categorias erradas

            # 3. RE-RANKING POR TICKER
            if ticker:
                if doc_ticker == ticker.upper():
                    final_score += 1.0 # Prioridade absoluta para o ativo selecionado
                elif doc_ticker != "GERAL":
                    final_score -= 1.5 # Joga ativos concorrentes para o fim da fila

            # 4. DECAY DE TEMPO (Recência)
            if doc_timestamp > 0:
                hours_old = (current_time - doc_timestamp) / 3600
                time_decay = max(0, 0.3 * (1 - (hours_old / 48))) # Bônus agressivo para docs < 48h
                final_score += time_decay

            scored_docs.append((final_score, doc))

        # Ordena pelo score final (Re-ranking) e retorna os top k
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        return [doc for score, doc in scored_docs[:k]]

if __name__ == "__main__":
    # Exemplo de uso inicial
    rag = RAGManager()
    # rag.create_kb_from_directory("data/reports") # Descomente quando tiver PDFs lá
