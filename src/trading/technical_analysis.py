import pandas as pd
import ta
from loguru import logger
import os

class TechnicalAnalysis:
    """
    Realiza o cálculo de indicadores técnicos em dataframes de ativos da B3.
    """
    
    def __init__(self, data_path: str):
        """
        Inicializa com o caminho para um arquivo CSV de um ativo.
        """
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Arquivo não encontrado: {data_path}")
        self.df = pd.read_csv(data_path)
        logger.info(f"Dados carregados para análise técnica de: {data_path}")

    def calculate_indicators(self) -> pd.DataFrame:
        """
        Calcula 40+ indicadores técnicos (Tendência, Momentum, Volatilidade, Volume).
        """
        logger.info("Calculando 40+ indicadores técnicos de elite...")
        
        # Sanitização: garante tipos numéricos e remove linhas inválidas
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
        self.df = self.df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'])

        if self.df.empty:
            logger.warning("Sem barras válidas após sanitização; nenhum indicador calculado.")
            return self.df
        if len(self.df) < 50:
            logger.warning(
                "Série curta (%d barras); janelas longas (ex.: SMA 200) podem ficar majoritariamente NaN.",
                len(self.df),
            )

        try:
            close = self.df['Close']
            high = self.df['High']
            low = self.df['Low']
            volume = self.df['Volume']

            # --- 1. TENDÊNCIA (Trend) ---
            self.df['SMA_20'] = ta.trend.SMAIndicator(close, window=20).sma_indicator()
            self.df['SMA_50'] = ta.trend.SMAIndicator(close, window=50).sma_indicator()
            self.df['SMA_200'] = ta.trend.SMAIndicator(close, window=200).sma_indicator()
            self.df['EMA_12'] = ta.trend.EMAIndicator(close, window=12).ema_indicator()
            self.df['EMA_26'] = ta.trend.EMAIndicator(close, window=26).ema_indicator()
            self.df['MACD'] = ta.trend.MACD(close).macd()
            self.df['MACD_Signal'] = ta.trend.MACD(close).macd_signal()
            self.df['MACD_Diff'] = ta.trend.MACD(close).macd_diff()
            self.df['ADX'] = ta.trend.ADXIndicator(high, low, close).adx()
            self.df['CCI'] = ta.trend.CCIIndicator(high, low, close).cci()
            self.df['Ichimoku_A'] = ta.trend.IchimokuIndicator(high, low).ichimoku_a()
            self.df['Ichimoku_B'] = ta.trend.IchimokuIndicator(high, low).ichimoku_b()

            aroon = ta.trend.AroonIndicator(high, low, window=25)
            self.df['Aroon_Up'] = aroon.aroon_up()
            self.df['Aroon_Down'] = aroon.aroon_down()

            self.df['PSAR'] = ta.trend.PSARIndicator(high, low, close).psar()
            self.df['Vortex_Pos'] = ta.trend.VortexIndicator(high, low, close).vortex_indicator_pos()
            self.df['Vortex_Neg'] = ta.trend.VortexIndicator(high, low, close).vortex_indicator_neg()

            # --- 2. MOMENTUM ---
            self.df['RSI'] = ta.momentum.RSIIndicator(close, window=14).rsi()
            self.df['Stoch_K'] = ta.momentum.StochasticOscillator(high, low, close).stoch()
            self.df['Stoch_D'] = ta.momentum.StochasticOscillator(high, low, close).stoch_signal()
            self.df['Stoch_RSI'] = ta.momentum.StochRSIIndicator(close).stochrsi()
            self.df['Awesome_Osc'] = ta.momentum.AwesomeOscillatorIndicator(high, low).awesome_oscillator()
            self.df['TSI'] = ta.momentum.TSIIndicator(close).tsi()
            self.df['UO'] = ta.momentum.UltimateOscillator(high, low, close).ultimate_oscillator()
            self.df['Williams_R'] = ta.momentum.WilliamsRIndicator(high, low, close).williams_r()
            self.df['ROC'] = ta.momentum.ROCIndicator(close).roc()

            # --- 3. VOLATILIDADE (Volatility) ---
            indicator_bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
            self.df['BB_High'] = indicator_bb.bollinger_hband()
            self.df['BB_Low'] = indicator_bb.bollinger_lband()
            self.df['BB_Mid'] = indicator_bb.bollinger_mavg()
            self.df['BB_Width'] = indicator_bb.bollinger_wband()
            self.df['ATR'] = ta.volatility.AverageTrueRange(high, low, close).average_true_range()
            self.df['UI'] = ta.volatility.UlcerIndex(close).ulcer_index()
            self.df['KC_High'] = ta.volatility.KeltnerChannel(high, low, close).keltner_channel_hband()
            self.df['KC_Low'] = ta.volatility.KeltnerChannel(high, low, close).keltner_channel_lband()

            # --- 4. VOLUME & INSTITUCIONAL ---
            self.df['OBV'] = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
            self.df['Chaikin_MF'] = ta.volume.ChaikinMoneyFlowIndicator(high, low, close, volume).chaikin_money_flow()
            self.df['MFI'] = ta.volume.MFIIndicator(high, low, close, volume).money_flow_index()

            # Média Móvel de Volume para detecção de anomalias
            self.df['Volume_SMA_20'] = ta.trend.SMAIndicator(volume, window=20).sma_indicator()
            self.df['Vol_Abnormal'] = self.df['Volume'] / self.df['Volume_SMA_20']

            # VWAP (Volume Weighted Average Price) - Onde as instituições operam
            typical_price = (high + low + close) / 3
            self.df['VWAP'] = (typical_price * volume).cumsum() / volume.cumsum()
            self.df['Dist_VWAP'] = (close - self.df['VWAP']) / self.df['VWAP'] * 100

            # --- 5. DIVERGÊNCIAS (Alta Precisão) ---
            self.df['Price_High_10'] = high.rolling(window=10).max()
            self.df['RSI_High_10'] = self.df['RSI'].rolling(window=10).max()
            self.df['Bear_Div'] = (high > high.shift(5)) & (self.df['RSI'] < self.df['RSI'].shift(5))
            self.df['Bull_Div'] = (low < low.shift(5)) & (self.df['RSI'] > self.df['RSI'].shift(5))

            # --- 6. SMC (Smart Money Concepts) REFINADO ---
            self.df['MSB_Bull'] = (close > self.df['Price_High_10'].shift(1)) & (volume > self.df['Volume_SMA_20'])

            self.df['FVG_Up'] = (self.df['Low'].shift(-1) > self.df['High'].shift(1)) & \
                                (self.df['Close'] > self.df['Open']) & \
                                (self.df['Volume'] > self.df['Volume_SMA_20'] * 1.2)

            self.df['FVG_Down'] = (self.df['High'].shift(-1) < self.df['Low'].shift(1)) & \
                                  (self.df['Close'] < self.df['Open']) & \
                                  (self.df['Volume'] > self.df['Volume_SMA_20'] * 1.2)

            return self.df
        except Exception:
            logger.exception("Falha ao calcular indicadores técnicos; retornando DataFrame parcial ou só OHLCV.")
            return self.df

    def save_analysis(self, output_path: str):
        """Salva o dataframe com indicadores em um novo arquivo CSV."""
        self.df.to_csv(output_path, index=False)
        logger.success(f"Análise técnica salva com sucesso em: {output_path}")

if __name__ == "__main__":
    # Exemplo de uso para PETR4
    try:
        data_file = r"data\PETR4_2020-01-01_to_2026-03-18.csv"
        ta_engine = TechnicalAnalysis(data_file)
        df_analyzed = ta_engine.calculate_indicators()
        
        output_file = r"data\PETR4_analyzed.csv"
        ta_engine.save_analysis(output_file)
        
        # Mostrar os últimos resultados
        print("\n--- ÚLTIMOS RESULTADOS TÉCNICOS (PETR4) ---")
        print(df_analyzed[['Date', 'Close', 'RSI', 'SMA_20', 'SMA_50']].tail())
        
    except Exception as e:
        logger.error(f"Erro na análise técnica: {e}")
