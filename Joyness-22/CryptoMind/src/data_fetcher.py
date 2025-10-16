import requests
import pandas as pd
from datetime import datetime
from src.config import BINANCE_API_BASE_URL, SYMBOL, KLINE_INTERVAL, KLINE_LIMIT


class BinanceDataFetcher:
    def __init__(self):
        self.base_url = BINANCE_API_BASE_URL
        self.symbol = SYMBOL
        
    def get_current_price(self):
        endpoint = f"{self.base_url}/api/v3/ticker/price"
        params = {"symbol": self.symbol}
        
        try:
            response = requests.get(endpoint, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            return float(data['price'])
        except requests.exceptions.RequestException as e:
            print(f"Error fetching current price: {e}")
            return None
    
    def get_historical_klines(self):
        endpoint = f"{self.base_url}/api/v3/klines"
        params = {
            "symbol": self.symbol,
            "interval": KLINE_INTERVAL,
            "limit": KLINE_LIMIT
        }
        
        try:
            response = requests.get(endpoint, params=params, timeout=10)
            response.raise_for_status()
            klines = response.json()
            
            df = pd.DataFrame(klines, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_asset_volume', 'number_of_trades',
                'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
            ])
            
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df['close'] = df['close'].astype(float)
            df['high'] = df['high'].astype(float)
            df['low'] = df['low'].astype(float)
            df['open'] = df['open'].astype(float)
            df['volume'] = df['volume'].astype(float)
            
            return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
        except requests.exceptions.RequestException as e:
            print(f"Error fetching historical klines: {e}")
            return None
    
    def get_historical_klines_for_ai(self, interval="1h", limit=500):
        endpoint = f"{self.base_url}/api/v3/klines"
        params = {
            "symbol": self.symbol,
            "interval": interval,
            "limit": limit
        }
        
        try:
            response = requests.get(endpoint, params=params, timeout=30)
            response.raise_for_status()
            klines = response.json()
            
            df = pd.DataFrame(klines, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_asset_volume', 'number_of_trades',
                'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
            ])
            
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df['close'] = df['close'].astype(float)
            df['high'] = df['high'].astype(float)
            df['low'] = df['low'].astype(float)
            df['open'] = df['open'].astype(float)
            df['volume'] = df['volume'].astype(float)
            
            return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
        except requests.exceptions.RequestException as e:
            print(f"Error fetching historical klines for AI: {e}")
            return None
    
    def get_24h_stats(self):
        endpoint = f"{self.base_url}/api/v3/ticker/24hr"
        params = {"symbol": self.symbol}
        
        try:
            response = requests.get(endpoint, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            return {
                'price_change': float(data['priceChange']),
                'price_change_percent': float(data['priceChangePercent']),
                'high_price': float(data['highPrice']),
                'low_price': float(data['lowPrice']),
                'volume': float(data['volume'])
            }
        except requests.exceptions.RequestException as e:
            print(f"Error fetching 24h stats: {e}")
            return None
