import sys
import os
from datetime import datetime
from src.data_fetcher import BinanceDataFetcher
from src.technical_analysis import TechnicalAnalyzer
from src.signal_generator import SignalGenerator
from src.ai_model import LSTMPredictor


def print_header():
    print("=" * 80)
    print(" " * 25 + "JOYNES - CRYPTO TRADING ASSISTANT")
    print("=" * 80)
    print()


def print_market_data(current_price, stats):
    print("\n" + "─" * 80)
    print("  MARKET DATA - BTC/USDT")
    print("─" * 80)
    print(f"  Current Price:     ${current_price:,.2f}")
    
    if stats:
        print(f"  24h Change:        ${stats['price_change']:,.2f} ({stats['price_change_percent']:.2f}%)")
        print(f"  24h High:          ${stats['high_price']:,.2f}")
        print(f"  24h Low:           ${stats['low_price']:,.2f}")
        print(f"  24h Volume:        {stats['volume']:,.2f} BTC")
    print("─" * 80)


def print_indicators(indicators):
    print("\n" + "─" * 80)
    print("  TECHNICAL INDICATORS")
    print("─" * 80)
    
    print(f"\n  RSI (14):          {indicators.get('rsi', 0):.2f}")
    
    print(f"\n  MACD:")
    print(f"    MACD Line:       {indicators.get('macd', 0):.2f}")
    print(f"    Signal Line:     {indicators.get('macd_signal', 0):.2f}")
    print(f"    Histogram:       {indicators.get('macd_diff', 0):.2f}")
    
    print(f"\n  Moving Averages:")
    print(f"    SMA (20):        ${indicators.get('sma_short', 0):,.2f}")
    print(f"    SMA (50):        ${indicators.get('sma_long', 0):,.2f}")
    print(f"    EMA (12):        ${indicators.get('ema_short', 0):,.2f}")
    print(f"    EMA (26):        ${indicators.get('ema_long', 0):,.2f}")
    
    print("─" * 80)


def print_signal(signal_data):
    print("\n" + "═" * 80)
    print("  TRADE SIGNAL ANALYSIS")
    print("═" * 80)
    
    print("\n  Individual Indicators:")
    for signal in signal_data['individual_signals']:
        print(f"    • {signal}")
    
    signal = signal_data['signal']
    strength = signal_data['strength']
    
    print(f"\n  Signal Strength:   {strength:.1f}")
    
    print("\n  " + "─" * 76)
    if signal == "BUY":
        print(f"  RECOMMENDATION:    🟢 {signal} 🟢")
        print("  " + "─" * 76)
        print("  Indicators suggest a buying opportunity.")
    elif signal == "SELL":
        print(f"  RECOMMENDATION:    🔴 {signal} 🔴")
        print("  " + "─" * 76)
        print("  Indicators suggest a selling opportunity.")
    else:
        print(f"  RECOMMENDATION:    🟡 {signal} 🟡")
        print("  " + "─" * 76)
        print("  Indicators are mixed. Consider holding your position.")
    
    print("═" * 80)


def print_ai_prediction(direction, confidence):
    print("\n" + "═" * 80)
    print("  AI MODEL PREDICTION")
    print("═" * 80)
    
    if direction == "UP":
        print(f"\n  🤖 AI Prediction:  📈 {direction} 📈")
        print(f"  Confidence:        {confidence:.2f}%")
        print("\n  The AI model predicts the price will move UP in the next candle.")
    elif direction == "DOWN":
        print(f"\n  🤖 AI Prediction:  📉 {direction} 📉")
        print(f"  Confidence:        {confidence:.2f}%")
        print("\n  The AI model predicts the price will move DOWN in the next candle.")
    else:
        print(f"\n  AI model prediction unavailable.")
    
    print("═" * 80)


def train_ai_model(fetcher):
    print("\n" + "=" * 80)
    print("  INITIALIZING AI MODEL")
    print("=" * 80)
    
    model = LSTMPredictor(model_path="model.h5", sequence_length=60)
    
    if os.path.exists("model.h5"):
        print("\nFound existing trained model (model.h5)")
        print("Loading existing model...")
        model.load_model()
        return model
    
    print("\nFetching 500 historical candles (1h interval) for training...")
    df_ai = fetcher.get_historical_klines_for_ai(interval="1h", limit=500)
    
    if df_ai is None or df_ai.empty:
        print("Error: Could not fetch training data.")
        return None
    
    print(f"Successfully fetched {len(df_ai)} candles")
    
    prices = df_ai['close'].values
    
    success = model.train(prices, epochs=50, batch_size=32)
    
    if not success:
        return None
    
    return model


def main():
    print_header()
    print(f"Analysis Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}\n")
    
    print("Fetching data from Binance...")
    
    fetcher = BinanceDataFetcher()
    
    current_price = fetcher.get_current_price()
    if current_price is None:
        print("Error: Could not fetch current price. Please check your internet connection.")
        sys.exit(1)
    
    stats = fetcher.get_24h_stats()
    
    df = fetcher.get_historical_klines()
    if df is None or df.empty:
        print("Error: Could not fetch historical data. Please check your internet connection.")
        sys.exit(1)
    
    print("Calculating technical indicators...")
    
    analyzer = TechnicalAnalyzer(df)
    indicators = analyzer.calculate_all_indicators()
    
    print("Generating trade signal...")
    
    signal_gen = SignalGenerator(indicators, current_price)
    signal_data = signal_gen.generate_signal()
    
    print_market_data(current_price, stats)
    print_indicators(indicators)
    print_signal(signal_data)
    
    print("\n" + "─" * 80)
    print("  AI-POWERED PREDICTION")
    print("─" * 80)
    print("\nInitializing AI model for next price movement prediction...")
    
    ai_model = train_ai_model(fetcher)
    
    if ai_model:
        print("\nMaking prediction based on recent price movements...")
        
        df_recent = fetcher.get_historical_klines_for_ai(interval="1h", limit=100)
        if df_recent is not None and not df_recent.empty:
            recent_prices = df_recent['close'].values
            direction, confidence = ai_model.predict_next_move(recent_prices)
            
            if direction and confidence:
                print_ai_prediction(direction, confidence)
            else:
                print("\nAI prediction could not be generated.")
        else:
            print("\nCould not fetch recent data for prediction.")
    else:
        print("\nAI model training failed or was skipped.")
    
    print("\n" + "=" * 80)
    print("  Analysis Complete")
    print("=" * 80)
    print("\nNote: This is for educational purposes only. Not financial advice.")
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nAnalysis interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)
