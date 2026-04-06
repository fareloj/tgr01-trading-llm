import requests
import json

def test_binance_api():
    tickers = ["BTC", "ETH", "SOL", "BNB"]
    print("--- TESTANDO API BINANCE LIVE ---")
    
    for ticker in tickers:
        symbol = f"{ticker}BRL"
        url = f"https://api.binance.com/api/v3/ticker/price?symbol={symbol}"
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                data = response.json()
                price = float(data['price'])
                print(f"[SUCESSO] {ticker}: R$ {price:,.2f}")
            else:
                print(f"[ERRO] {ticker}: Status {response.status_code}")
        except Exception as e:
            print(f"[FALHA] {ticker}: {str(e)}")

if __name__ == "__main__":
    test_binance_api()
