
"""
Scalping Analyzer - محلل الصفقات القصيرة المتقدم - النسخة المحسّنة
نظام ذكاء اصطناعي خارق لتحليل الصفقات السريعة (5-20 دقيقة)
مع دعم LONG و SHORT
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import sys
import os

# إضافة مسار المشروع للاستيراد
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_fetcher import BinanceDataFetcher
from src.technical_analysis import TechnicalAnalyzer
from src.ai_model import LSTMPredictor
import warnings
warnings.filterwarnings('ignore')


class ScalpingAnalyzer:
    """محلل صفقات السكالبينج المتقدم - النسخة المحسّنة"""
    
    def __init__(self):
        self.fetcher = BinanceDataFetcher()
        self.ai_model = LSTMPredictor(model_path="scalping_model.h5", sequence_length=30)
        self._initialize_scalping_model()
        
    def _initialize_scalping_model(self):
        """تحميل أو تدريب نموذج السكالبينج"""
        import os
        model_path = "CryptoMind/scalping_model.h5"
        
        if os.path.exists(model_path):
            print("📂 تحميل نموذج السكالبينج...")
            success = self.ai_model.load_model()
            if not success:
                print("⚠️ فشل تحميل النموذج، إعادة التدريب...")
                self._train_scalping_model()
        else:
            print("🧠 تدريب نموذج السكالبينج للمرة الأولى...")
            self._train_scalping_model()
    
    def _train_scalping_model(self):
        """تدريب نموذج السكالبينج"""
        df = self.fetcher.get_historical_klines_for_ai(interval="1m", limit=1500)
        if df is not None and not df.empty and len(df) >= 200:
            print(f"✅ تدريب نموذج السكالبينج على {len(df)} نقطة")
            # استخدام train_supreme بدلاً من train
            self.ai_model.train_supreme(df, epochs=200, batch_size=16)
        else:
            print("⚠️ بيانات غير كافية لتدريب السكالبينج")
    
    def analyze_scalping_opportunity(self, investment_amount: float = 2.0, trade_type: str = "LONG"):
        """
        تحليل شامل لفرص السكالبينج مع دعم Long و Short
        
        Args:
            investment_amount: المبلغ المراد الاستثمار به (بالدولار)
            trade_type: نوع الصفقة (LONG للشراء، SHORT للبيع)
            
        Returns:
            dict: تحليل متقدم يشمل التوصية، الأرباح المتوقعة، نسبة النجاح
        """
        try:
            # 1️⃣ جمع البيانات من إطارات زمنية متعددة للدقة القصوى
            data_1m = self.fetcher.get_historical_klines_for_ai(interval="1m", limit=100)
            data_3m = self.fetcher.get_historical_klines_for_ai(interval="3m", limit=100)
            data_5m = self.fetcher.get_historical_klines_for_ai(interval="5m", limit=50)
            data_15m = self.fetcher.get_historical_klines_for_ai(interval="15m", limit=30)
            current_price = self.fetcher.get_current_price()
            
            if data_1m is None or current_price is None:
                return self._error_response("فشل في جلب البيانات")
            
            # 2️⃣ التحليل الفني المتقدم متعدد الإطارات
            technical_score = self._ultra_advanced_technical_analysis(
                data_1m, data_3m, data_5m, data_15m, current_price, trade_type
            )
            
            # 3️⃣ تحليل AI متطور بشكل خارق
            ai_score = self._supreme_ai_analysis(data_1m, data_3m, trade_type)
            
            # 4️⃣ تحليل حجم التداول والزخم المتقدم
            volume_score = self._advanced_volume_momentum_analysis(data_1m, data_3m, data_5m)
            
            # 5️⃣ تحليل السيولة وعمق السوق
            liquidity_score = self._market_depth_analysis(data_1m)
            
            # 6️⃣ تحليل الأنماط السعرية
            pattern_score = self._pattern_recognition_analysis(data_1m, data_5m)
            
            # 7️⃣ تحليل قوة الاتجاه
            trend_score = self._trend_strength_analysis(data_1m, data_5m, data_15m, trade_type)
            
            # 8️⃣ دمج جميع التحليلات بنظام أوزان ذكي
            final_analysis = self._combine_all_analyses_advanced(
                technical_score, ai_score, volume_score, liquidity_score,
                pattern_score, trend_score, current_price, investment_amount, trade_type
            )
            
            return final_analysis
            
        except Exception as e:
            print(f"❌ خطأ في تحليل السكالبينج: {e}")
            return self._error_response(str(e))
    
    def _ultra_advanced_technical_analysis(self, df_1m, df_3m, df_5m, df_15m, current_price, trade_type):
        """تحليل فني متقدم جداً مع أوزان ديناميكية"""
        score = 0
        signals = []
        max_score = 25  # زيادة الحد الأقصى
        
        # تحليل 1 دقيقة - للحظات الحرجة
        analyzer_1m = TechnicalAnalyzer(df_1m)
        indicators_1m = analyzer_1m.calculate_all_indicators()
        
        # RSI متعدد المستويات
        rsi = indicators_1m.get('rsi', 50)
        if trade_type == "LONG":
            if rsi < 20:
                score += 4
                signals.append(f"🔥 RSI فرصة ذهبية: {rsi:.1f}")
            elif rsi < 30:
                score += 3
                signals.append(f"✅ RSI قوي جداً: {rsi:.1f}")
            elif rsi < 40:
                score += 1.5
                signals.append(f"✓ RSI جيد: {rsi:.1f}")
            elif rsi > 75:
                score -= 3
                signals.append(f"⚠️ RSI تشبع شرائي: {rsi:.1f}")
        else:  # SHORT
            if rsi > 80:
                score += 4
                signals.append(f"🔥 RSI فرصة بيع ذهبية: {rsi:.1f}")
            elif rsi > 70:
                score += 3
                signals.append(f"✅ RSI قوي للبيع: {rsi:.1f}")
            elif rsi > 60:
                score += 1.5
                signals.append(f"✓ RSI جيد للبيع: {rsi:.1f}")
            elif rsi < 25:
                score -= 3
                signals.append(f"⚠️ RSI تشبع بيعي: {rsi:.1f}")
        
        # Stochastic للدقة القصوى
        stoch_k = indicators_1m.get('stoch_k', 50)
        stoch_d = indicators_1m.get('stoch_d', 50)
        
        if trade_type == "LONG":
            if stoch_k < 15 and stoch_d < 15:
                score += 3.5
                signals.append("🚀 Stochastic: فرصة انفجارية")
            elif stoch_k > stoch_d and stoch_k < 50:
                score += 2
                signals.append("📈 Stochastic: تقاطع صاعد قوي")
        else:
            if stoch_k > 85 and stoch_d > 85:
                score += 3.5
                signals.append("🔻 Stochastic: فرصة هبوط قوية")
            elif stoch_k < stoch_d and stoch_k > 50:
                score += 2
                signals.append("📉 Stochastic: تقاطع هابط قوي")
        
        # Bollinger Bands للانفجارات
        bb_position = indicators_1m.get('bb_position', 50)
        if trade_type == "LONG":
            if bb_position < 3:
                score += 4
                signals.append("💥 BB: انفجار سعري وشيك")
            elif bb_position < 10:
                score += 2.5
                signals.append("⚡ BB: قرب الحد السفلي")
        else:
            if bb_position > 97:
                score += 4
                signals.append("💥 BB: انهيار سعري وشيك")
            elif bb_position > 90:
                score += 2.5
                signals.append("⚡ BB: قرب الحد العلوي")
        
        # تحليل 5 دقائق للاتجاه
        analyzer_5m = TechnicalAnalyzer(df_5m)
        indicators_5m = analyzer_5m.calculate_all_indicators()
        
        ema_short = indicators_5m.get('ema_short')
        ema_long = indicators_5m.get('ema_long')
        
        if ema_short and ema_long:
            if trade_type == "LONG":
                if ema_short > ema_long * 1.002:
                    score += 2.5
                    signals.append("🎯 EMA: اتجاه صاعد قوي جداً")
                elif ema_short > ema_long:
                    score += 1.5
                    signals.append("↗️ EMA: اتجاه صاعد")
            else:
                if ema_short < ema_long * 0.998:
                    score += 2.5
                    signals.append("🎯 EMA: اتجاه هابط قوي جداً")
                elif ema_short < ema_long:
                    score += 1.5
                    signals.append("↘️ EMA: اتجاه هابط")
        
        # MACD للزخم
        macd = indicators_1m.get('macd', 0)
        macd_signal = indicators_1m.get('macd_signal', 0)
        
        if trade_type == "LONG":
            if macd > macd_signal and macd > 0:
                score += 2
                signals.append("⚡ MACD: زخم صاعد قوي")
        else:
            if macd < macd_signal and macd < 0:
                score += 2
                signals.append("⚡ MACD: زخم هابط قوي")
        
        # Ichimoku Cloud - مؤشر ياباني قوي
        ichimoku_position = indicators_1m.get('ichimoku_cloud_position', 'INSIDE')
        if trade_type == "LONG" and ichimoku_position == "ABOVE":
            score += 3
            signals.append("🏯 Ichimoku: فوق السحابة - صعودي قوي")
        elif trade_type == "SHORT" and ichimoku_position == "BELOW":
            score += 3
            signals.append("🏯 Ichimoku: تحت السحابة - هبوطي قوي")
        
        # SuperTrend - اتجاه قوي
        supertrend_dir = indicators_1m.get('supertrend_direction', 'SELL')
        if (trade_type == "LONG" and supertrend_dir == "BUY") or \
           (trade_type == "SHORT" and supertrend_dir == "SELL"):
            score += 2.5
            signals.append(f"🎯 SuperTrend: {supertrend_dir} قوي جداً")
        
        # VWAP - السعر المرجح بالحجم
        price_vs_vwap = indicators_1m.get('price_vs_vwap', 'BELOW')
        if trade_type == "LONG" and price_vs_vwap == "BELOW":
            score += 1.5
            signals.append("💰 VWAP: السعر تحت VWAP - فرصة شراء")
        elif trade_type == "SHORT" and price_vs_vwap == "ABOVE":
            score += 1.5
            signals.append("💰 VWAP: السعر فوق VWAP - فرصة بيع")
        
        # MFI - Money Flow Index
        mfi = indicators_1m.get('mfi', 50)
        if trade_type == "LONG" and mfi < 25:
            score += 2
            signals.append(f"💸 MFI: تدفق نقدي ضعيف {mfi:.1f} - فرصة")
        elif trade_type == "SHORT" and mfi > 75:
            score += 2
            signals.append(f"💸 MFI: تدفق نقدي مرتفع {mfi:.1f} - فرصة بيع")
        
        # تحليل 15 دقيقة للسياق العام
        analyzer_15m = TechnicalAnalyzer(df_15m)
        indicators_15m = analyzer_15m.calculate_all_indicators()
        
        rsi_15m = indicators_15m.get('rsi', 50)
        if trade_type == "LONG" and rsi_15m < 45:
            score += 1.5
            signals.append("📊 RSI-15m: دعم الاتجاه الصاعد")
        elif trade_type == "SHORT" and rsi_15m > 55:
            score += 1.5
            signals.append("📊 RSI-15m: دعم الاتجاه الهابط")
        
        return {
            'score': score,
            'max_score': max_score,
            'signals': signals,
            'indicators': indicators_1m
        }
    
    def _supreme_ai_analysis(self, df_1m, df_3m, trade_type):
        """تحليل AI متطور بشكل خارق"""
        score = 0
        signals = []
        max_score = 15
        
        if df_1m is None or df_1m.empty:
            return {
                'score': 0, 
                'max_score': max_score, 
                'signals': ['AI: بيانات غير كافية'],
                'ai_confidence': 0,
                'direction': 'UNKNOWN'
            }
        
        # التحقق من وجود بيانات كافية
        if len(df_1m) < self.ai_model.sequence_length:
            return {
                'score': 0,
                'max_score': max_score,
                'signals': ['AI: بيانات غير كافية للتحليل'],
                'ai_confidence': 0,
                'direction': 'UNKNOWN'
            }
        
        try:
            # تنبؤ AI - تمرير DataFrame كامل
            direction, confidence = self.ai_model.predict_next_move(df_1m)
            
            if direction is None or confidence is None:
                return {
                    'score': 0,
                    'max_score': max_score,
                    'signals': ['AI: فشل التنبؤ'],
                    'ai_confidence': 0,
                    'direction': 'UNKNOWN'
                }
            
            if trade_type == "LONG":
                if direction == 'UP':
                    if confidence > 80:
                        score += 6
                        signals.append(f"🤖 AI ثقة خارقة: {confidence:.1f}% صعود")
                    elif confidence > 70:
                        score += 4.5
                        signals.append(f"🤖 AI ثقة عالية جداً: {confidence:.1f}% صعود")
                    elif confidence > 60:
                        score += 3
                        signals.append(f"🤖 AI ثقة جيدة: {confidence:.1f}% صعود")
                else:
                    if confidence > 70:
                        score -= 4
                        signals.append(f"⚠️ AI تحذير: {confidence:.1f}% هبوط")
            else:  # SHORT
                if direction == 'DOWN':
                    if confidence > 80:
                        score += 6
                        signals.append(f"🤖 AI ثقة خارقة: {confidence:.1f}% هبوط")
                    elif confidence > 70:
                        score += 4.5
                        signals.append(f"🤖 AI ثقة عالية جداً: {confidence:.1f}% هبوط")
                    elif confidence > 60:
                        score += 3
                        signals.append(f"🤖 AI ثقة جيدة: {confidence:.1f}% هبوط")
                else:
                    if confidence > 70:
                        score -= 4
                        signals.append(f"⚠️ AI تحذير: {confidence:.1f}% صعود")
            
            # تحليل معدل التغيير من DataFrame
            if len(df_1m) >= 10:
                recent_prices = df_1m['close'].tail(10).values
                short_momentum = (recent_prices[-1] - recent_prices[-5]) / recent_prices[-5] * 100
                medium_momentum = (recent_prices[-1] - recent_prices[-10]) / recent_prices[-10] * 100
                
                if trade_type == "LONG":
                    if short_momentum > 0.2 and medium_momentum > 0.3:
                        score += 2.5
                        signals.append(f"📈 زخم قوي: {short_momentum:.2f}%")
                else:
                    if short_momentum < -0.2 and medium_momentum < -0.3:
                        score += 2.5
                        signals.append(f"📉 زخم هابط قوي: {short_momentum:.2f}%")
            
            return {
                'score': score,
                'max_score': max_score,
                'signals': signals,
                'ai_confidence': confidence if ((trade_type == "LONG" and direction == "UP") or (trade_type == "SHORT" and direction == "DOWN")) else 100 - confidence,
                'direction': direction
            }
            
        except Exception as e:
            print(f"❌ خطأ في تحليل AI: {e}")
            import traceback
            traceback.print_exc()
            return {
                'score': 0,
                'max_score': max_score,
                'signals': [f'AI: خطأ - {str(e)[:50]}'],
                'ai_confidence': 0,
                'direction': 'UNKNOWN'
            }
    
    def _advanced_volume_momentum_analysis(self, df_1m, df_3m, df_5m):
        """تحليل حجم التداول والزخم المتقدم"""
        score = 0
        signals = []
        max_score = 10
        
        if len(df_1m) < 10:
            return {'score': 0, 'max_score': max_score, 'signals': ['حجم: بيانات غير كافية']}
        
        # تحليل حجم 1 دقيقة
        recent_volumes_1m = df_1m['volume'].tail(10).values
        avg_volume_1m = np.mean(recent_volumes_1m[:-1])
        current_volume_1m = recent_volumes_1m[-1]
        
        # ارتفاع حجم التداول = اهتمام شديد
        if current_volume_1m > avg_volume_1m * 3:
            score += 4
            signals.append("💎 حجم تداول ضخم جداً (3x)")
        elif current_volume_1m > avg_volume_1m * 2:
            score += 3
            signals.append("💰 حجم تداول ضخم (2x)")
        elif current_volume_1m > avg_volume_1m * 1.5:
            score += 2
            signals.append("📊 حجم تداول مرتفع (1.5x)")
        
        # تحليل اتجاه الحجم
        volume_trend = np.polyfit(range(len(recent_volumes_1m)), recent_volumes_1m, 1)[0]
        if volume_trend > 0:
            score += 1.5
            signals.append("📈 حجم متزايد باستمرار")
        
        # تحليل السعر مع الحجم (Price-Volume Confirmation)
        price_changes = df_1m['close'].tail(5).pct_change().values[1:]
        volume_changes = df_1m['volume'].tail(5).pct_change().values[1:]
        
        correlation = np.corrcoef(price_changes, volume_changes)[0, 1]
        if correlation > 0.5:
            score += 1.5
            signals.append("✅ تأكيد السعر-الحجم قوي")
        
        return {
            'score': score,
            'max_score': max_score,
            'signals': signals
        }
    
    def _market_depth_analysis(self, df):
        """تحليل السيولة وعمق السوق"""
        score = 0
        signals = []
        max_score = 5
        
        if len(df) < 5:
            return {'score': 0, 'max_score': max_score, 'signals': []}
        
        recent_spreads = (df['high'] - df['low']).tail(10).values
        avg_spread = np.mean(recent_spreads)
        current_price = df['close'].iloc[-1]
        
        spread_percent = (avg_spread / current_price) * 100
        
        # سبريد منخفض = سيولة عالية
        if spread_percent < 0.03:
            score += 3
            signals.append("💧 سيولة ممتازة جداً")
        elif spread_percent < 0.05:
            score += 2
            signals.append("💧 سيولة ممتازة")
        elif spread_percent < 0.1:
            score += 1
            signals.append("💧 سيولة جيدة")
        
        # تحليل الاستقرار
        spread_volatility = np.std(recent_spreads) / avg_spread
        if spread_volatility < 0.2:
            score += 1.5
            signals.append("📏 استقرار عالي")
        
        return {
            'score': score,
            'max_score': max_score,
            'signals': signals,
            'expected_slippage': spread_percent
        }
    
    def _pattern_recognition_analysis(self, df_1m, df_5m):
        """تحليل الأنماط السعرية المتقدم"""
        score = 0
        signals = []
        max_score = 8
        
        if len(df_1m) < 5:
            return {'score': 0, 'max_score': max_score, 'signals': []}
        
        last_candles = df_1m.tail(5)
        
        # تحليل شموع 1 دقيقة
        for idx, row in last_candles.iterrows():
            body_size = abs(row['close'] - row['open'])
            candle_range = row['high'] - row['low']
            
            if candle_range > 0:
                body_ratio = body_size / candle_range
                
                # شمعة قوية
                if body_ratio > 0.75:
                    if row['close'] > row['open']:
                        score += 0.8
                        signals.append("🟢 شمعة صاعدة قوية")
                    else:
                        score += 0.8
                        signals.append("🔴 شمعة هابطة قوية")
                
                # Hammer/Hanging Man
                lower_shadow = min(row['open'], row['close']) - row['low']
                upper_shadow = row['high'] - max(row['open'], row['close'])
                
                if lower_shadow > body_size * 2.5 and upper_shadow < body_size * 0.5:
                    score += 2
                    signals.append("🔨 نمط المطرقة القوي")
                elif upper_shadow > body_size * 2.5 and lower_shadow < body_size * 0.5:
                    score += 2
                    signals.append("☄️ نمط الشهاب القوي")
        
        # تحليل نمط الاختراق
        recent_highs = df_5m['high'].tail(10).values
        recent_lows = df_5m['low'].tail(10).values
        current_price = df_1m['close'].iloc[-1]
        
        resistance = np.max(recent_highs[:-1])
        support = np.min(recent_lows[:-1])
        
        if current_price > resistance * 1.001:
            score += 2
            signals.append("🚀 اختراق المقاومة")
        elif current_price < support * 0.999:
            score += 2
            signals.append("💥 كسر الدعم")
        
        return {'score': score, 'max_score': max_score, 'signals': signals}
    
    def _trend_strength_analysis(self, df_1m, df_5m, df_15m, trade_type):
        """تحليل قوة الاتجاه"""
        score = 0
        signals = []
        max_score = 7
        
        # ADX-like calculation (قوة الاتجاه)
        if len(df_5m) >= 14:
            highs = df_5m['high'].tail(14).values
            lows = df_5m['low'].tail(14).values
            closes = df_5m['close'].tail(14).values
            
            tr = np.maximum(highs[1:] - lows[1:], 
                           np.maximum(abs(highs[1:] - closes[:-1]), 
                                    abs(lows[1:] - closes[:-1])))
            atr = np.mean(tr)
            
            price_change = closes[-1] - closes[0]
            trend_strength = abs(price_change) / (atr * 14) if atr > 0 else 0
            
            if trade_type == "LONG" and price_change > 0:
                if trend_strength > 1.5:
                    score += 4
                    signals.append("🌊 اتجاه صاعد قوي جداً")
                elif trend_strength > 1.0:
                    score += 2.5
                    signals.append("📊 اتجاه صاعد قوي")
            elif trade_type == "SHORT" and price_change < 0:
                if trend_strength > 1.5:
                    score += 4
                    signals.append("🌊 اتجاه هابط قوي جداً")
                elif trend_strength > 1.0:
                    score += 2.5
                    signals.append("📊 اتجاه هابط قوي")
        
        # تحليل التقارب بين الإطارات الزمنية
        prices_1m = df_1m['close'].tail(5).values
        prices_5m = df_5m['close'].tail(3).values
        
        trend_1m = prices_1m[-1] > prices_1m[0]
        trend_5m = prices_5m[-1] > prices_5m[0]
        
        if (trade_type == "LONG" and trend_1m and trend_5m) or \
           (trade_type == "SHORT" and not trend_1m and not trend_5m):
            score += 2
            signals.append("🎯 تقارب الإطارات الزمنية")
        
        return {'score': score, 'max_score': max_score, 'signals': signals}
    
    def _combine_all_analyses_advanced(self, technical, ai, volume, liquidity, pattern, trend, current_price, investment, trade_type):
        """دمج جميع التحليلات بنظام أوزان ذكي متطور"""
        
        # نظام أوزان ديناميكي
        weights = {
            'technical': 0.25,
            'ai': 0.25,
            'volume': 0.20,
            'liquidity': 0.10,
            'pattern': 0.10,
            'trend': 0.10
        }
        
        # حساب النقاط المرجحة
        weighted_score = (
            (technical['score'] / technical['max_score'] * 100 * weights['technical']) +
            (ai['score'] / ai['max_score'] * 100 * weights['ai']) +
            (volume['score'] / volume['max_score'] * 100 * weights['volume']) +
            (liquidity['score'] / liquidity['max_score'] * 100 * weights['liquidity']) +
            (pattern['score'] / pattern['max_score'] * 100 * weights['pattern']) +
            (trend['score'] / trend['max_score'] * 100 * weights['trend'])
        )
        
        total_score = (
            technical['score'] + ai['score'] + volume['score'] + 
            liquidity['score'] + pattern['score'] + trend['score']
        )
        
        max_total_score = (
            technical['max_score'] + ai['max_score'] + volume['max_score'] + 
            liquidity['max_score'] + pattern['max_score'] + trend['max_score']
        )
        
        # نسبة النجاح (محسّنة)
        success_rate = weighted_score
        
        # تحديد نوع التوصية (أكثر صرامة)
        if success_rate >= 85 and total_score >= 50:
            recommendation = "STRONG_BUY" if trade_type == "LONG" else "STRONG_SELL"
            action_text = f"🟢 {'شراء قوي جداً' if trade_type == 'LONG' else 'بيع قوي جداً'} - فرصة ذهبية!"
            confidence_level = "ثقة عالية جداً"
        elif success_rate >= 75 and total_score >= 42:
            recommendation = "BUY" if trade_type == "LONG" else "SELL"
            action_text = f"🟢 {'شراء' if trade_type == 'LONG' else 'بيع'} - فرصة ممتازة"
            confidence_level = "ثقة عالية"
        elif success_rate >= 65 and total_score >= 35:
            recommendation = "MODERATE_BUY" if trade_type == "LONG" else "MODERATE_SELL"
            action_text = f"🟡 يمكنك {'الشراء' if trade_type == 'LONG' else 'البيع'} بحذر"
            confidence_level = "ثقة متوسطة"
        elif success_rate >= 50:
            recommendation = "HOLD"
            action_text = "⚪ انتظر فرصة أفضل"
            confidence_level = "محايد"
        else:
            recommendation = "AVOID"
            action_text = "🔴 لا تدخل - المخاطر عالية"
            confidence_level = "تحذير"
        
        # حساب الأرباح المتوقعة
        profit_calculation = self._calculate_expected_profit_advanced(
            recommendation, success_rate, current_price, investment, 
            liquidity.get('expected_slippage', 0.05), trade_type
        )
        
        # جمع جميع الإشارات
        all_signals = (
            technical['signals'] + ai['signals'] + volume['signals'] + 
            liquidity['signals'] + pattern['signals'] + trend['signals']
        )
        
        return {
            'recommendation': recommendation,
            'action_text': action_text,
            'success_rate': success_rate,
            'confidence_level': confidence_level,
            'total_score': total_score,
            'max_score': max_total_score,
            'current_price': current_price,
            'investment_amount': investment,
            'trade_type': trade_type,
            'profit_scenarios': profit_calculation,
            'signals': all_signals,
            'timeframe': "5-20 دقيقة",
            'analysis_breakdown': {
                'technical': f"{technical['score']:.1f}/{technical['max_score']}",
                'ai': f"{ai['score']:.1f}/{ai['max_score']}",
                'volume': f"{volume['score']:.1f}/{volume['max_score']}",
                'liquidity': f"{liquidity['score']:.1f}/{liquidity['max_score']}",
                'pattern': f"{pattern['score']:.1f}/{pattern['max_score']}",
                'trend': f"{trend['score']:.1f}/{trend['max_score']}"
            },
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
    
    def _calculate_expected_profit_advanced(self, recommendation, success_rate, price, investment, slippage, trade_type):
        """حساب الأرباح المتوقعة مع دعم LONG و SHORT"""
        
        coins = investment / price
        
        # نسب ربح محسّنة بناءً على قوة الإشارة
        if "STRONG" in recommendation:
            profit_percentages = {
                'conservative': 0.9,
                'moderate': 1.8,
                'aggressive': 3.0
            }
        elif recommendation in ["BUY", "SELL"]:
            profit_percentages = {
                'conservative': 0.6,
                'moderate': 1.2,
                'aggressive': 2.2
            }
        elif "MODERATE" in recommendation:
            profit_percentages = {
                'conservative': 0.4,
                'moderate': 0.8,
                'aggressive': 1.4
            }
        else:
            profit_percentages = {
                'conservative': 0,
                'moderate': 0,
                'aggressive': 0
            }
        
        scenarios = {}
        
        for scenario, profit_percent in profit_percentages.items():
            if trade_type == "LONG":
                target_price = price * (1 + profit_percent / 100)
                gross_profit = (target_price - price) * coins
            else:  # SHORT
                target_price = price * (1 - profit_percent / 100)
                gross_profit = (price - target_price) * coins
            
            fees = 0.1
            total_costs = slippage + fees
            net_profit = gross_profit * (1 - total_costs / 100)
            roi = (net_profit / investment) * 100
            
            scenarios[scenario] = {
                'target_price': round(target_price, 2),
                'profit_percent': profit_percent,
                'gross_profit': round(gross_profit, 3),
                'net_profit': round(net_profit, 3),
                'roi': round(roi, 2),
                'coins_bought': round(coins, 6)
            }
        
        # وقف الخسارة
        stop_loss_percent = 0.6
        if trade_type == "LONG":
            stop_loss_price = price * (1 - stop_loss_percent / 100)
        else:
            stop_loss_price = price * (1 + stop_loss_percent / 100)
        
        max_loss = investment * (stop_loss_percent / 100)
        
        scenarios['stop_loss'] = {
            'price': round(stop_loss_price, 2),
            'max_loss': round(max_loss, 3),
            'percent': stop_loss_percent
        }
        
        return scenarios
    
    def _error_response(self, error_msg):
        """استجابة خطأ"""
        return {
            'recommendation': 'ERROR',
            'action_text': f'❌ خطأ: {error_msg}',
            'success_rate': 0,
            'signals': [],
            'profit_scenarios': {}
        }


# إنشاء نسخة عامة
scalping_analyzer = ScalpingAnalyzer()
