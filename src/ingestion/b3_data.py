import yfinance as yf
import pandas as pd
import os
from loguru import logger
from datetime import datetime

class B3DataDownloader:
    """
    Uma classe para baixar dados históricos de ativos da B3 (Bolsa de Valores brasileira)
    utilizando a biblioteca yfinance.
    """

    def __init__(self, tickers: list[str]):
        """
        Inicializa o downloader com uma lista de tickers.

        Args:
            tickers (list[str]): Uma lista de tickers de ações. Ex: ['PETR4.SA', 'VALE3.SA']
        """
        if not isinstance(tickers, list) or not all(isinstance(t, str) for t in tickers):
            raise ValueError("Tickers deve ser uma lista de strings.")
        self.tickers = tickers
        logger.add(os.path.join("logs", "ingestion.log"), rotation="10 MB")

    def download_historical_data(self, start_date: str, end_date: str, output_dir: str = "data"):
        """
        Baixa os dados históricos para os tickers especificados e os salva em arquivos CSV.

        Args:
            start_date (str): Data de início no formato 'YYYY-MM-DD'.
            end_date (str): Data de fim no formato 'YYYY-MM-DD'.
            output_dir (str): O diretório onde os arquivos CSV serão salvos.
        """
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            logger.info(f"Diretório criado: {output_dir}")

        for ticker in self.tickers:
            try:
                logger.info(f"Baixando dados para {ticker} de {start_date} a {end_date}...")
                data = yf.download(ticker, start=start_date, end=end_date, progress=False)

                if data.empty:
                    logger.warning(f"Nenhum dado encontrado para {ticker} no período especificado.")
                    continue

                file_path = os.path.join(output_dir, f"{ticker.replace('.SA', '')}_{start_date}_to_{end_date}.csv")
                data.to_csv(file_path)
                logger.success(f"Dados para {ticker} salvos com sucesso em {file_path}")

            except Exception as e:
                logger.error(f"Falha ao baixar dados para {ticker}: {e}")

if __name__ == "__main__":
    # Exemplo de uso
    target_tickers = ['PETR4.SA', 'VALE3.SA', 'ITUB4.SA', 'BBDC4.SA', 'ABEV3.SA']
    downloader = B3DataDownloader(tickers=target_tickers)
    
    today = datetime.now().strftime('%Y-%m-%d')
    
    print("Iniciando download dos dados históricos...")
    downloader.download_historical_data(start_date="2020-01-01", end_date=today)
    print("Download concluído. Verifique a pasta 'data' e 'logs'.")
