import requests
from bs4 import BeautifulSoup
from loguru import logger
import time

def get_elite_news():
    """Busca manchetes de portais de elite de cripto."""
    news = []
    
    # 1. CoinDesk (Exemplo de scraping simples)
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        res = requests.get("https://www.coindesk.com/tag/bitcoin/", headers=headers, timeout=10)
        soup = BeautifulSoup(res.text, 'html.parser')
        
        # Busca títulos (ajustar seletores conforme necessário)
        titles = soup.find_all('h3', limit=5)
        for t in titles:
            news.append(f"CoinDesk: {t.get_text(strip=True)}")
    except Exception as e:
        logger.warning(f"Erro ao buscar no CoinDesk: {e}")

    # 2. CoinTelegraph
    try:
        res = requests.get("https://cointelegraph.com/tags/bitcoin", headers=headers, timeout=10)
        soup = BeautifulSoup(res.text, 'html.parser')
        titles = soup.find_all('span', class_='post-card-inline__title', limit=5)
        for t in titles:
            news.append(f"CoinTelegraph: {t.get_text(strip=True)}")
    except Exception as e:
        logger.warning(f"Erro ao buscar no CoinTelegraph: {e}")

    return news[:8]

if __name__ == "__main__":
    print("--- BUSCANDO MANCHETES DE ELITE ---")
    for n in get_elite_news():
        print(n)
