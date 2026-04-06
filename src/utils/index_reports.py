from src.rag.rag_engine import RAGManager
from loguru import logger
import os

def index_reports():
    reports_dir = "data/reports"
    rag_persist_dir = "data/vectorstore"
    
    logger.info("Iniciando indexação dos relatórios simulados...")
    rag = RAGManager(persist_directory=rag_persist_dir)
    rag.create_kb_from_directory(reports_dir)
    logger.success("Indexação concluída com sucesso!")

if __name__ == "__main__":
    index_reports()
