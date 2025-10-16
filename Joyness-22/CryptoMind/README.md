# Joynes - AI-Based Crypto Trading Assistant

Joynes is a Python-based cryptocurrency trading assistant that combines technical analysis with AI-powered predictions to provide comprehensive trade signals for BTC/USDT market data from Binance.

## Features

- **Real-time Market Data**: Fetches live BTC/USDT prices and 24-hour statistics from Binance
- **Technical Analysis**: Calculates multiple indicators including:
  - RSI (Relative Strength Index)
  - MACD (Moving Average Convergence Divergence)
  - SMA (Simple Moving Averages)
  - EMA (Exponential Moving Averages)
- **AI-Powered Predictions**: LSTM neural network that predicts next price movement (UP/DOWN) with confidence scoring
- **Automated Signals**: Generates clear BUY, SELL, or HOLD recommendations
- **Model Training**: Trains on 500 historical candles (1h interval) for accurate predictions
- **Model Persistence**: Saves trained model (model.h5) for reuse in future predictions
- **Clean Console Output**: Displays all data in an organized, easy-to-read format
- **Web Dashboard**: Modern, responsive web interface with real-time updates
- **Auto-Refresh**: Dashboard updates every 60 seconds automatically
- **Interactive Charts**: Visual price history with matplotlib-generated charts

## Requirements

- Python 3.11+
- requests
- pandas
- numpy
- ta (Technical Analysis library)
- tensorflow (Deep Learning framework)
- keras (Neural Network API)
- scikit-learn (Machine Learning utilities)
- flask (Web framework)
- matplotlib (Chart generation)

## Installation

All dependencies are already installed. Simply run the application.

## Usage

### Web Dashboard (Recommended)

Run the Flask web dashboard:

```bash
python app.py
```

Then open your browser to `http://localhost:5000` to see the interactive dashboard featuring:
- Real-time BTC/USDT price updates
- Trade signals (BUY/SELL/HOLD) with strength indicators
- AI predictions (UP/DOWN) with confidence scores
- Price chart showing last 50 candles
- Technical indicators (RSI, MACD)
- Auto-refresh every 60 seconds

### Console Application

Run the command-line version:

```bash
python main.py
```

The application will:
1. Fetch current BTC/USDT price and market data
2. Download historical candlestick data (15m and 1h intervals)
3. Calculate technical indicators (RSI, MACD, Moving Averages)
4. Analyze the indicators and generate a trade signal
5. Train LSTM model on 500 historical candles (first run) or load existing model
6. Generate AI prediction for next price movement with confidence score
7. Display a comprehensive report with both technical and AI analysis

## Project Structure

```
Joynes/
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration constants
│   ├── data_fetcher.py        # Binance API integration
│   ├── technical_analysis.py  # Indicator calculations
│   ├── signal_generator.py    # Trade signal logic
│   └── ai_model.py            # LSTM model for price prediction
├── templates/
│   └── dashboard.html         # Web dashboard UI (Tailwind CSS)
├── static/
│   └── charts/                # Generated chart images
├── ai_core.py                 # Core trading logic (used by both CLI and web)
├── app.py                     # Flask web application
├── main.py                    # Command-line application
├── model.h5                   # Trained AI model (created after first run)
├── model_scaler.pkl           # Scaler for AI model preprocessing
├── README.md                  # This file
└── .gitignore                 # Git ignore patterns
```

## Output Example

The application displays:
- Current market data (price, 24h change, high, low, volume)
- Technical indicator values (RSI, MACD, Moving Averages)
- Individual indicator signals
- Overall recommendation (BUY/SELL/HOLD)
- Signal strength score
- AI model prediction (UP/DOWN) with confidence percentage

## AI Model Details

The LSTM (Long Short-Term Memory) neural network:
- **Architecture**: 3-layer LSTM with dropout for regularization
- **Training Data**: 500 historical 1-hour candles from Binance
- **Input**: 60-step sequences of closing prices
- **Output**: Binary classification (UP or DOWN movement)
- **Confidence**: Probability score converted to percentage
- **Model File**: Automatically saved as `model.h5` after training
- **Reusability**: Loads existing model on subsequent runs (no retraining needed)

## Future Enhancements

- Web dashboard with real-time charts and interactive predictions
- Support for multiple trading pairs and cryptocurrencies
- Historical backtesting capabilities with performance metrics
- Alert notifications via email/SMS
- Model retraining scheduler with performance tracking
- Integration with trading APIs for automated execution
- Sentiment analysis from social media and news

## Disclaimer

**This tool is for educational purposes only and should not be considered financial advice. Always do your own research before making investment decisions.**

## License

This project is open source and available for educational use.
