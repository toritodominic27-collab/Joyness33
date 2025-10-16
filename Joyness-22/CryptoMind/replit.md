# Joynes - AI-Based Crypto Trading Assistant

## Overview
Joynes is a Python-based cryptocurrency trading assistant that combines technical analysis with AI-powered predictions. The system fetches real-time market data from Binance, analyzes BTC/USDT pairs using multiple technical indicators (RSI, MACD, moving averages), and uses an LSTM neural network to predict the next price movement with confidence scoring.

## Project Goals
- Fetch real-time cryptocurrency data from Binance public API
- Perform technical analysis using industry-standard indicators
- Use AI/ML (LSTM) to predict price movements
- Generate clear, actionable trade signals with confidence scores
- Save and reuse trained models for efficiency
- Enable easy expansion to a web dashboard

## Current State
The project features a complete AI-powered trading assistant with modular components for data fetching, technical analysis, signal generation, and LSTM-based predictions. It includes both a Flask web dashboard and a console application. The web dashboard provides a modern, responsive interface with real-time updates, interactive charts, and auto-refresh functionality.

## Recent Changes
- Project initialization (October 14, 2025)
- Installed Python 3.11 with required libraries (requests, pandas, numpy, ta)
- Created modular project structure
- Added AI module with LSTM neural network (October 14, 2025)
- Installed TensorFlow, Keras, and scikit-learn for ML capabilities
- Implemented model training on 500 historical candles (1h interval)
- Added prediction system with UP/DOWN classification and confidence scoring
- Updated data fetcher to support multiple intervals and limits
- Integrated AI predictions into main application workflow
- Added Flask web dashboard with modern UI (October 14, 2025)
- Installed Flask and matplotlib for web interface and chart generation
- Created ai_core.py module to centralize trading logic
- Implemented real-time price charts using matplotlib
- Added Tailwind CSS for responsive, modern design
- Configured auto-refresh (60-second intervals) for live updates

## Project Architecture
```
Joynes/
├── src/
│   ├── data_fetcher.py       # Binance API integration
│   ├── technical_analysis.py # Indicator calculations
│   ├── signal_generator.py   # Trade signal logic
│   ├── ai_model.py           # LSTM neural network for predictions
│   ├── config.py             # Configuration constants
│   └── __init__.py
├── templates/
│   └── dashboard.html        # Flask web dashboard template
├── static/
│   └── charts/               # Generated chart images
├── ai_core.py                # Core trading logic module
├── app.py                    # Flask web application
├── main.py                   # Console application entry point
├── model.h5                  # Trained LSTM model (created after first run)
├── model_scaler.pkl          # Scaler for model preprocessing
├── .gitignore                # Python ignore patterns
├── README.md                 # User-facing documentation
└── replit.md                 # This file
```

## Dependencies
- **requests**: HTTP library for API calls to Binance
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **ta**: Technical analysis indicator library
- **tensorflow**: Deep learning framework for LSTM model
- **keras**: High-level neural network API
- **scikit-learn**: Machine learning utilities for preprocessing
- **flask**: Web framework for dashboard
- **matplotlib**: Chart generation for price visualization
- **joblib**: Model and scaler serialization

## User Preferences
None specified yet.
