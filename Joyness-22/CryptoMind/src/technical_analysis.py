import pandas as pd
import numpy as np
from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange
from src.config import (
    RSI_PERIOD, MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    SMA_SHORT, SMA_LONG, EMA_SHORT, EMA_LONG
)


class TechnicalAnalyzer:
    def __init__(self, df):
        self.df = df.copy()
        self.indicators = {}
        
    def calculate_rsi(self):
        rsi_indicator = RSIIndicator(close=self.df['close'], window=RSI_PERIOD)
        self.df['rsi'] = rsi_indicator.rsi()
        current_rsi = self.df['rsi'].iloc[-1]
        self.indicators['rsi'] = current_rsi
        return current_rsi
    
    def calculate_macd(self):
        macd_indicator = MACD(
            close=self.df['close'],
            window_fast=MACD_FAST,
            window_slow=MACD_SLOW,
            window_sign=MACD_SIGNAL
        )
        self.df['macd'] = macd_indicator.macd()
        self.df['macd_signal'] = macd_indicator.macd_signal()
        self.df['macd_diff'] = macd_indicator.macd_diff()
        
        current_macd = self.df['macd'].iloc[-1]
        current_signal = self.df['macd_signal'].iloc[-1]
        current_diff = self.df['macd_diff'].iloc[-1]
        
        self.indicators['macd'] = current_macd
        self.indicators['macd_signal'] = current_signal
        self.indicators['macd_diff'] = current_diff
        
        return current_macd, current_signal, current_diff
    
    def calculate_sma(self):
        sma_short_indicator = SMAIndicator(close=self.df['close'], window=SMA_SHORT)
        sma_long_indicator = SMAIndicator(close=self.df['close'], window=SMA_LONG)
        
        self.df['sma_short'] = sma_short_indicator.sma_indicator()
        self.df['sma_long'] = sma_long_indicator.sma_indicator()
        
        current_sma_short = self.df['sma_short'].iloc[-1]
        current_sma_long = self.df['sma_long'].iloc[-1]
        
        self.indicators['sma_short'] = current_sma_short
        self.indicators['sma_long'] = current_sma_long
        
        return current_sma_short, current_sma_long
    
    def calculate_ema(self):
        ema_short_indicator = EMAIndicator(close=self.df['close'], window=EMA_SHORT)
        ema_long_indicator = EMAIndicator(close=self.df['close'], window=EMA_LONG)
        
        self.df['ema_short'] = ema_short_indicator.ema_indicator()
        self.df['ema_long'] = ema_long_indicator.ema_indicator()
        
        current_ema_short = self.df['ema_short'].iloc[-1]
        current_ema_long = self.df['ema_long'].iloc[-1]
        
        self.indicators['ema_short'] = current_ema_short
        self.indicators['ema_long'] = current_ema_long
        
        return current_ema_short, current_ema_long
    
    def calculate_bollinger_bands(self):
        """حساب Bollinger Bands - يساعد في تحديد التشبع"""
        bb_indicator = BollingerBands(close=self.df['close'], window=20, window_dev=2)
        
        self.df['bb_upper'] = bb_indicator.bollinger_hband()
        self.df['bb_middle'] = bb_indicator.bollinger_mavg()
        self.df['bb_lower'] = bb_indicator.bollinger_lband()
        
        current_bb_upper = self.df['bb_upper'].iloc[-1]
        current_bb_middle = self.df['bb_middle'].iloc[-1]
        current_bb_lower = self.df['bb_lower'].iloc[-1]
        current_price = self.df['close'].iloc[-1]
        
        # حساب موقع السعر في النطاق
        bb_position = (current_price - current_bb_lower) / (current_bb_upper - current_bb_lower) * 100
        
        self.indicators['bb_upper'] = current_bb_upper
        self.indicators['bb_middle'] = current_bb_middle
        self.indicators['bb_lower'] = current_bb_lower
        self.indicators['bb_position'] = bb_position
        
        return bb_position
    
    def calculate_stochastic(self):
        """حساب Stochastic Oscillator - مؤشر قوة الزخم"""
        stoch_indicator = StochasticOscillator(
            high=self.df['high'],
            low=self.df['low'],
            close=self.df['close'],
            window=14,
            smooth_window=3
        )
        
        self.df['stoch_k'] = stoch_indicator.stoch()
        self.df['stoch_d'] = stoch_indicator.stoch_signal()
        
        current_stoch_k = self.df['stoch_k'].iloc[-1]
        current_stoch_d = self.df['stoch_d'].iloc[-1]
        
        self.indicators['stoch_k'] = current_stoch_k
        self.indicators['stoch_d'] = current_stoch_d
        
        return current_stoch_k, current_stoch_d
    
    def calculate_atr(self):
        """حساب Average True Range - قياس التقلب"""
        atr_indicator = AverageTrueRange(
            high=self.df['high'],
            low=self.df['low'],
            close=self.df['close'],
            window=14
        )
        
        self.df['atr'] = atr_indicator.average_true_range()
        current_atr = self.df['atr'].iloc[-1]
        
        self.indicators['atr'] = current_atr
        
        return current_atr
    
    def calculate_ichimoku(self):
        """حساب Ichimoku Cloud - مؤشر ياباني متقدم للاتجاه"""
        # Tenkan-sen (Conversion Line) - 9 periods
        high_9 = self.df['high'].rolling(window=9).max()
        low_9 = self.df['low'].rolling(window=9).min()
        tenkan_sen = (high_9 + low_9) / 2
        
        # Kijun-sen (Base Line) - 26 periods
        high_26 = self.df['high'].rolling(window=26).max()
        low_26 = self.df['low'].rolling(window=26).min()
        kijun_sen = (high_26 + low_26) / 2
        
        # Senkou Span A (Leading Span A)
        senkou_span_a = ((tenkan_sen + kijun_sen) / 2).shift(26)
        
        # Senkou Span B (Leading Span B) - 52 periods
        high_52 = self.df['high'].rolling(window=52).max()
        low_52 = self.df['low'].rolling(window=52).min()
        senkou_span_b = ((high_52 + low_52) / 2).shift(26)
        
        self.df['ichimoku_tenkan'] = tenkan_sen
        self.df['ichimoku_kijun'] = kijun_sen
        self.df['ichimoku_senkou_a'] = senkou_span_a
        self.df['ichimoku_senkou_b'] = senkou_span_b
        
        current_price = self.df['close'].iloc[-1]
        current_tenkan = tenkan_sen.iloc[-1] if not pd.isna(tenkan_sen.iloc[-1]) else current_price
        current_kijun = kijun_sen.iloc[-1] if not pd.isna(kijun_sen.iloc[-1]) else current_price
        current_senkou_a = senkou_span_a.iloc[-1] if not pd.isna(senkou_span_a.iloc[-1]) else current_price
        current_senkou_b = senkou_span_b.iloc[-1] if not pd.isna(senkou_span_b.iloc[-1]) else current_price
        
        # تحديد موقع السعر بالنسبة للسحابة
        cloud_top = max(current_senkou_a, current_senkou_b)
        cloud_bottom = min(current_senkou_a, current_senkou_b)
        
        if current_price > cloud_top:
            cloud_position = "ABOVE"  # صعودي قوي
        elif current_price < cloud_bottom:
            cloud_position = "BELOW"  # هبوطي قوي
        else:
            cloud_position = "INSIDE"  # محايد
        
        self.indicators['ichimoku_tenkan'] = current_tenkan
        self.indicators['ichimoku_kijun'] = current_kijun
        self.indicators['ichimoku_cloud_position'] = cloud_position
        
        return cloud_position
    
    def calculate_supertrend(self, period=10, multiplier=3):
        """حساب SuperTrend - مؤشر اتجاه قوي جداً"""
        atr = AverageTrueRange(
            high=self.df['high'],
            low=self.df['low'],
            close=self.df['close'],
            window=period
        ).average_true_range()
        
        hl_avg = (self.df['high'] + self.df['low']) / 2
        
        upper_band = hl_avg + (multiplier * atr)
        lower_band = hl_avg - (multiplier * atr)
        
        supertrend = pd.Series(index=self.df.index, dtype=float)
        direction = pd.Series(index=self.df.index, dtype=int)
        
        for i in range(1, len(self.df)):
            if pd.isna(supertrend.iloc[i-1]):
                supertrend.iloc[i] = upper_band.iloc[i]
                direction.iloc[i] = -1
            else:
                if self.df['close'].iloc[i] > supertrend.iloc[i-1]:
                    supertrend.iloc[i] = lower_band.iloc[i]
                    direction.iloc[i] = 1
                else:
                    supertrend.iloc[i] = upper_band.iloc[i]
                    direction.iloc[i] = -1
        
        self.df['supertrend'] = supertrend
        self.df['supertrend_direction'] = direction
        
        current_direction = direction.iloc[-1] if not pd.isna(direction.iloc[-1]) else 0
        current_supertrend = supertrend.iloc[-1] if not pd.isna(supertrend.iloc[-1]) else self.df['close'].iloc[-1]
        
        self.indicators['supertrend'] = current_supertrend
        self.indicators['supertrend_direction'] = "BUY" if current_direction == 1 else "SELL"
        
        return "BUY" if current_direction == 1 else "SELL"
    
    def calculate_vwap(self):
        """حساب VWAP - Volume Weighted Average Price"""
        typical_price = (self.df['high'] + self.df['low'] + self.df['close']) / 3
        vwap = (typical_price * self.df['volume']).cumsum() / self.df['volume'].cumsum()
        
        self.df['vwap'] = vwap
        current_vwap = vwap.iloc[-1]
        current_price = self.df['close'].iloc[-1]
        
        self.indicators['vwap'] = current_vwap
        self.indicators['price_vs_vwap'] = "ABOVE" if current_price > current_vwap else "BELOW"
        
        return current_vwap
    
    def calculate_money_flow_index(self):
        """حساب MFI - Money Flow Index (RSI للحجم)"""
        typical_price = (self.df['high'] + self.df['low'] + self.df['close']) / 3
        money_flow = typical_price * self.df['volume']
        
        positive_flow = []
        negative_flow = []
        
        for i in range(1, len(typical_price)):
            if typical_price.iloc[i] > typical_price.iloc[i-1]:
                positive_flow.append(money_flow.iloc[i])
                negative_flow.append(0)
            else:
                positive_flow.append(0)
                negative_flow.append(money_flow.iloc[i])
        
        positive_mf = pd.Series(positive_flow).rolling(window=14).sum()
        negative_mf = pd.Series(negative_flow).rolling(window=14).sum()
        
        mfi = 100 - (100 / (1 + positive_mf / negative_mf.replace(0, 1)))
        
        self.df['mfi'] = mfi
        current_mfi = mfi.iloc[-1] if not pd.isna(mfi.iloc[-1]) else 50
        
        self.indicators['mfi'] = current_mfi
        
        return current_mfi
    
    def calculate_all_indicators(self):
        """حساب جميع المؤشرات الفنية المحسّنة + الحديثة"""
        self.calculate_rsi()
        self.calculate_macd()
        self.calculate_sma()
        self.calculate_ema()
        self.calculate_bollinger_bands()
        self.calculate_stochastic()
        self.calculate_atr()
        self.calculate_ichimoku()
        self.calculate_supertrend()
        self.calculate_vwap()
        self.calculate_money_flow_index()
        return self.indicators
    
    def get_indicator_summary(self):
        if not self.indicators:
            self.calculate_all_indicators()
        return self.indicators
