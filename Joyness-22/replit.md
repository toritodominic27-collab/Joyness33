# Joynes - AI-Based Crypto Trading Assistant

## Overview

Joynes is a Python-based cryptocurrency trading assistant that combines technical analysis with AI-powered predictions to provide comprehensive trade signals for BTC/USDT market data. The system fetches real-time market data from Binance's public API, analyzes it using industry-standard technical indicators (RSI, MACD, SMA, EMA), and uses an LSTM neural network to predict price movements. It provides both a console-based interface and a modern Flask web dashboard with auto-refreshing charts and real-time updates.

## Current State

The application is fully configured and running in the Replit environment. The Flask web dashboard is accessible on port 5000 and displays real-time crypto trading data with AI predictions.

## Recent Changes

- **October 15, 2025 (Latest)**: Interactive Trade Assistant System
  - Created `ai_trading_brain.py` - Intelligent decision engine combining technical indicators and AI predictions
  - Created `trade_database.py` - SQLite database for tracking open/closed trades with alerts
  - Created `trade_assistant.py` - Interactive Arabic-language trading assistant with NLP
  - Created `demo_assistant.py` - Console-based demo program
  - Added 4 new Flask API endpoints: `/api/assistant/chat`, `/api/recommendation/<asset>`, `/api/trades/open`, `/api/trades/stats`
  - System now supports: trade entry/exit recommendations, P&L tracking, automated alerts, natural language conversations in Arabic
  - Fixed datetime import issue in app.py for proper Flask integration
  
- **October 15, 2025**: Replit environment setup completed
  - Installed Python 3.11 and all required dependencies
  - Modified app.py to use lazy initialization for JoynesAI to prevent TensorFlow import errors
  - Configured Flask workflow on port 5000 with webview output
  - Set up autoscale deployment configuration for production
  - Added comprehensive .gitignore for Python project

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Application Structure

**Modular Design Pattern**: The application follows a clear separation of concerns with distinct modules for each responsibility:

- **Data Layer** (`data_fetcher.py`): Handles all external API communication with Binance
- **Analysis Layer** (`technical_analysis.py`): Performs technical indicator calculations
- **AI Layer** (`ai_model.py`): Manages LSTM model training, persistence, and predictions
- **Signal Layer** (`signal_generator.py`): Combines technical and AI signals into actionable recommendations
- **Presentation Layer** (`ai_core.py`, `main.py`, `app.py`): Provides console and web interfaces

**Rationale**: This modular approach allows independent development, testing, and modification of each component without affecting others. It also enables easy expansion to additional data sources, indicators, or ML models.

### AI/ML Architecture

**LSTM Neural Network for Price Prediction**:
- Uses sequence-based learning with 60-period lookback windows
- Three-layer LSTM architecture with dropout regularization (0.2) to prevent overfitting
- Binary classification approach (UP/DOWN) rather than regression for more reliable signals
- Model persistence through HDF5 format (`model.h5`) and pickle for scalers (`model_scaler.pkl`)

**Training Strategy**:
- Initial training on 500 historical 1-hour candles when model doesn't exist
- Early stopping callback to prevent overtraining
- MinMaxScaler normalization for price data to improve convergence
- Reuses saved models on subsequent runs to avoid retraining delays

**Rationale**: LSTM networks are well-suited for time-series prediction due to their ability to capture temporal dependencies. Binary classification provides clearer signals than attempting exact price predictions, which are inherently noisy. Model persistence ensures the application remains responsive after initial setup.

**Alternatives Considered**: Simpler models like ARIMA were considered but rejected due to their inability to capture non-linear patterns. Regression-based LSTM was rejected in favor of classification for more actionable outputs.

### Data Pipeline

**Binance Public API Integration**:
- Uses Binance's data API endpoint (`data-api.binance.vision`) rather than trading API
- No authentication required, making deployment simpler
- Fetches both real-time ticker data and historical OHLCV klines
- Configurable intervals and limits for different analysis needs

**Data Processing**:
- Pandas DataFrames for efficient time-series manipulation
- Type casting to ensure numeric operations work correctly
- Timestamp conversion from Unix milliseconds to datetime objects

**Rationale**: Public API endpoints avoid the complexity of API key management while providing sufficient data for analysis. Pandas provides robust time-series functionality needed for technical analysis.

### Technical Analysis Framework

**Indicator Library**: Uses the `ta` (Technical Analysis) library for standardized calculations:
- RSI with configurable period (default: 14)
- MACD with standard parameters (12, 26, 9)
- Multiple moving averages (SMA and EMA with various periods)

**Signal Generation Logic**:
- Strength-based scoring system that combines multiple indicators
- Threshold-based decision making (e.g., RSI overbought/oversold at 70/30)
- Considers both trend-following (moving averages) and momentum (RSI, MACD) signals

**Rationale**: Using a well-tested library ensures accurate calculations. The multi-indicator approach provides more robust signals than relying on a single metric.

### Web Dashboard Architecture

**Flask-Based Web Server**:
- Lightweight framework suitable for single-page dashboard
- Template-based rendering with Jinja2
- RESTful endpoint (`/api/data`) for AJAX updates

**Frontend Technology**:
- Tailwind CSS for responsive, modern styling without custom CSS
- Vanilla JavaScript for simplicity and minimal dependencies
- Auto-refresh mechanism (60-second intervals) for live updates

**Chart Generation**:
- Matplotlib with 'Agg' backend for server-side chart generation
- Base64 encoding for inline image embedding without file storage
- Dynamic chart updates with each data refresh

**Rationale**: Flask provides just enough functionality without the overhead of larger frameworks. Tailwind CSS enables rapid UI development. Server-side chart generation avoids JavaScript charting library complexity while maintaining compatibility.

**Pros**: Simple deployment, no frontend build process, works without JavaScript if needed
**Cons**: Server-side rendering is less performant than client-side charting for frequent updates

### Configuration Management

**Centralized Configuration** (`config.py`):
- All tunable parameters in a single location
- Clear naming conventions for each setting
- Easy modification without code changes

**Current Defaults**:
- 15-minute interval for main analysis (balance between responsiveness and noise)
- 1-hour interval for AI training (longer timeframe for better pattern recognition)
- 100 candles for technical analysis, 500 for AI training

**Rationale**: Centralized configuration prevents magic numbers scattered throughout code and makes parameter tuning straightforward.

### Model Persistence Strategy

**Dual Persistence Approach**:
- Neural network weights saved as HDF5 file (Keras standard)
- Data scaler saved as pickle file (scikit-learn standard)
- Automatic detection of existing models on startup

**Initialization Logic**:
- Checks for both model and scaler files before training
- Falls back to training if either is missing
- Prints status messages for transparency

**Rationale**: Separating model and scaler persistence follows framework conventions. The check-and-train approach ensures the application always works, whether starting fresh or reusing trained models.

## External Dependencies

### Third-Party Services

**Binance Data API**:
- Endpoint: `https://data-api.binance.vision`
- Purpose: Real-time and historical BTC/USDT market data
- Authentication: None required (public endpoints)
- Rate Limits: Subject to Binance's standard public API limits

### Python Libraries

**Data Processing**:
- `pandas`: Time-series data manipulation and analysis
- `numpy`: Numerical computing and array operations

**API Communication**:
- `requests`: HTTP client for Binance API calls

**Technical Analysis**:
- `ta`: Technical analysis indicator calculations (RSI, MACD, SMA, EMA)

**Machine Learning**:
- `tensorflow`: Deep learning framework
- `keras`: High-level neural network API (integrated with TensorFlow)
- `scikit-learn`: Data preprocessing (MinMaxScaler) and utilities
- `joblib`: Model persistence (scaler serialization)

**Web Framework**:
- `flask`: Lightweight web server and routing
- `matplotlib`: Chart generation for price history visualization

### Database/Storage

**File-Based Persistence**:
- `model.h5`: Trained LSTM neural network weights
- `model_scaler.pkl`: Fitted MinMaxScaler for price normalization
- No traditional database required

**Rationale**: File-based storage is sufficient for model persistence and avoids database overhead. The application operates primarily on real-time API data rather than maintaining historical records locally.

### Trade Assistant Architecture (NEW)

**Interactive Trading System**:
- **AI Trading Brain** (`ai_trading_brain.py`): Combines technical indicators and LSTM predictions to generate trade recommendations
  - Calculates optimal entry/exit points and stop-loss levels
  - Provides confidence scores (0-100%) for each recommendation
  - Integrates with whale movement data (expandable)
  
- **Trade Database** (`trade_database.py`): SQLite-based persistence for trade tracking
  - Stores open and closed trades with comprehensive details
  - Alert system for price targets and stop-loss monitoring
  - Performance statistics: win rate, average profit/loss, total P&L
  
- **Interactive Assistant** (`trade_assistant.py`): Natural language processing for Arabic conversations
  - Understands trade-related queries in Arabic
  - Automated trade monitoring every 30 seconds
  - Real-time alerts when price approaches targets or stop-loss
  - P&L calculations on demand

**API Endpoints**:
- `POST /api/assistant/chat`: Conversational interface for trade decisions
- `GET /api/recommendation/<asset>`: Get AI-powered trade recommendation
- `GET /api/trades/open`: List all open trades
- `GET /api/trades/stats`: View trading performance statistics

**Database Schema**:
```
open_trades: id, entry_price, target_price, stop_loss, confidence, opened_at
closed_trades: id, entry_price, exit_price, profit_loss, closed_at
```

**Rationale**: The trade assistant bridges AI analysis with practical trade execution, providing an interactive layer that helps users make informed decisions. SQLite was chosen for simplicity and portability. Arabic language support makes the system accessible to Arabic-speaking traders.