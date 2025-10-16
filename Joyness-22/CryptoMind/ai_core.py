import os
from datetime import datetime
from src.data_fetcher import BinanceDataFetcher
from src.technical_analysis import TechnicalAnalyzer
from src.signal_generator import SignalGenerator
from src.ai_model import LSTMPredictor


class JoynesAI:
    def __init__(self):
        self.fetcher = BinanceDataFetcher()
        self.ai_model = LSTMPredictor(model_path="model.h5", sequence_length=60)
        self._initialize_ai_model()
        
    def _initialize_ai_model(self):
        model_exists = os.path.exists("CryptoMind/model.h5")
        scaler_exists = os.path.exists("CryptoMind/model_scaler.pkl") or os.path.exists("CryptoMind/model_feature_scaler.pkl")
        
        if model_exists and scaler_exists:
            print("📂 تحميل نموذج AI الموجود...")
            success = self.ai_model.load_model()
            if not success:
                print("⚠️ فشل تحميل النموذج، إعادة التدريب...")
                self._train_ai_model()
        else:
            print("🧠 تدريب نموذج AI للمرة الأولى...")
            self._train_ai_model()
    
    def _train_ai_model(self):
        """تدريب نموذج AI"""
        df_ai = self.fetcher.get_historical_klines_for_ai(interval="1h", limit=1000)
        if df_ai is not None and not df_ai.empty and len(df_ai) >= 200:
            print(f"✅ تدريب النموذج على {len(df_ai)} نقطة بيانات")
            # تمرير DataFrame كامل بدلاً من prices فقط
            self.ai_model.train_supreme(df_ai, epochs=100, batch_size=32)
        else:
            print("⚠️ بيانات غير كافية للتدريب")
    
    def get_current_price(self):
        price = self.fetcher.get_current_price()
        return price if price else 0.0
    
    def get_market_stats(self):
        stats = self.fetcher.get_24h_stats()
        if stats:
            return {
                'price_change': stats['price_change'],
                'price_change_percent': stats['price_change_percent'],
                'high_price': stats['high_price'],
                'low_price': stats['low_price'],
                'volume': stats['volume']
            }
        return None
    
    def get_technical_indicators(self):
        df = self.fetcher.get_historical_klines()
        if df is None or df.empty:
            return None
        
        analyzer = TechnicalAnalyzer(df)
        indicators = analyzer.calculate_all_indicators()
        return indicators
    
    def get_trade_signal(self, current_price, indicators):
        if not indicators:
            return {'signal': 'HOLD', 'strength': 0, 'individual_signals': []}
        
        signal_gen = SignalGenerator(indicators, current_price)
        signal_data = signal_gen.generate_signal()
        return signal_data
    
    def get_ai_prediction(self):
        try:
            # جلب بيانات كافية للتنبؤ
            df_recent = self.fetcher.get_historical_klines_for_ai(interval="1h", limit=200)
            
            if df_recent is None or df_recent.empty:
                print("⚠️ فشل جلب البيانات للتنبؤ")
                return {'direction': 'UNKNOWN', 'confidence': 0.0}
            
            if len(df_recent) < self.ai_model.sequence_length:
                print(f"⚠️ بيانات غير كافية للتنبؤ: {len(df_recent)} < {self.ai_model.sequence_length}")
                return {'direction': 'UNKNOWN', 'confidence': 0.0}
            
            print(f"🔮 التنبؤ باستخدام {len(df_recent)} نقطة بيانات")
            
            # تمرير DataFrame كامل
            direction, confidence = self.ai_model.predict_next_move(df_recent)
            
            if direction and confidence:
                print(f"✅ AI: {direction} بثقة {confidence:.1f}%")
                return {'direction': direction, 'confidence': confidence}
            else:
                print("⚠️ فشل التنبؤ - قيم فارغة")
                return {'direction': 'UNKNOWN', 'confidence': 0.0}
                
        except Exception as e:
            print(f"❌ Error getting AI prediction: {e}")
            import traceback
            traceback.print_exc()
        
        return {'direction': 'UNKNOWN', 'confidence': 0.0}
    
    def get_price_history(self, limit=50):
        df = self.fetcher.get_historical_klines()
        if df is None or df.empty:
            return []
        
        prices = df['close'].tail(limit).tolist()
        timestamps = df['timestamp'].tail(limit).tolist()
        
        return {
            'prices': prices,
            'timestamps': [ts.strftime('%H:%M') for ts in timestamps]
        }
    
    def get_full_analysis(self):
        try:
            current_price = self.get_current_price()
            market_stats = self.get_market_stats()
            indicators = self.get_technical_indicators()
            signal_data = self.get_trade_signal(current_price, indicators)
            ai_prediction = self.get_ai_prediction()
            price_history = self.get_price_history(50)
            
            return {
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC'),
                'current_price': current_price,
                'market_stats': market_stats,
                'indicators': indicators,
                'signal': signal_data,
                'ai_prediction': ai_prediction,
                'price_history': price_history
            }
        except Exception as e:
            print(f"Error in full analysis: {e}")
            return {
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC'),
                'error': str(e)
            }
