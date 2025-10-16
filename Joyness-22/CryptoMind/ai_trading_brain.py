"""
AI Trading Brain - محرك القرارات الذكية للتداول
يجمع بين التحليل الفني، التنبؤات AI، ويحسب نقاط الدخول والخروج ووقف الخسارة
"""

import os
from datetime import datetime
from src.data_fetcher import BinanceDataFetcher
from src.technical_analysis import TechnicalAnalyzer
from src.signal_generator import SignalGenerator
from src.ai_model import LSTMPredictor


class TradingBrain:
    def __init__(self):
        self.fetcher = BinanceDataFetcher()
        self.ai_model = LSTMPredictor(model_path="model.h5", sequence_length=60)
        self._initialize_ai_model()
        self.whale_bias = 0.0  # تأثير تحركات الحيتان على القرار
        
    def _initialize_ai_model(self):
        """تحميل أو تدريب نموذج LSTM"""
        if os.path.exists("model.h5") and os.path.exists("model_scaler.pkl"):
            self.ai_model.load_model()
        else:
            print("تدريب نموذج AI للمرة الأولى...")
            df_ai = self.fetcher.get_historical_klines_for_ai(interval="1h", limit=500)
            if df_ai is not None and not df_ai.empty:
                prices = df_ai['close'].values
                self.ai_model.train(prices, epochs=50, batch_size=32)
    
    def analyze(self, asset="BTC"):
        """
        تحليل شامل لعملة معينة وإعطاء توصية تداول
        
        Returns:
            dict: {
                'signal': 'BUY' | 'SELL' | 'WAIT',
                'current_price': float,
                'suggested_entry': float,
                'target_price': float,
                'stop_loss': float,
                'confidence': float (0-100),
                'reasoning': str,
                'indicators': dict
            }
        """
        try:
            # جلب البيانات الحالية
            current_price = self.fetcher.get_current_price()
            df = self.fetcher.get_historical_klines()
            
            if df is None or df.empty or current_price is None:
                return self._error_response("فشل في جلب بيانات السوق")
            
            # التحليل الفني
            analyzer = TechnicalAnalyzer(df)
            indicators = analyzer.calculate_all_indicators()
            
            # إشارة التداول
            signal_gen = SignalGenerator(indicators, current_price)
            signal_data = signal_gen.generate_signal()
            
            # تنبؤ AI
            df_recent = self.fetcher.get_historical_klines_for_ai(interval="1h", limit=100)
            ai_direction = 'UNKNOWN'
            ai_confidence = 50.0
            
            if df_recent is not None and not df_recent.empty:
                recent_prices = df_recent['close'].values
                direction, confidence = self.ai_model.predict_next_move(recent_prices)
                if direction:
                    ai_direction = direction
                    ai_confidence = confidence
            
            # دمج القرارات
            final_signal, confidence, entry, target, stop_loss, reasoning = self._combine_signals(
                signal_data, ai_direction, ai_confidence, current_price, indicators
            )
            
            return {
                'signal': final_signal,
                'current_price': current_price,
                'suggested_entry': entry,
                'target_price': target,
                'stop_loss': stop_loss,
                'confidence': confidence,
                'reasoning': reasoning,
                'indicators': indicators,
                'ai_prediction': ai_direction,
                'technical_strength': signal_data['strength']
            }
            
        except Exception as e:
            print(f"خطأ في التحليل: {e}")
            return self._error_response(str(e))
    
    def _combine_signals(self, technical_signal, ai_direction, ai_confidence, current_price, indicators):
        """
        دمج محسّن للإشارات - معايير أكثر صرامة لضمان النجاح
        """
        tech_signal = technical_signal['signal']
        tech_strength = technical_signal['strength']
        
        # حساب الثقة الكلية - نبدأ من نقطة محايدة
        base_confidence = 50.0
        
        # المؤشرات الفنية - وزن أكبر (حتى 35%)
        tech_weight = min(abs(tech_strength) * 8, 35)
        if tech_signal == 'BUY':
            base_confidence += tech_weight
        elif tech_signal == 'SELL':
            base_confidence -= tech_weight
        
        # AI - وزن معتدل (حتى 25%)
        ai_weight = (ai_confidence - 50) * 0.5
        if ai_direction == 'UP':
            base_confidence += ai_weight
        elif ai_direction == 'DOWN':
            base_confidence -= ai_weight
        
        # مكافأة التوافق - إذا AI والتحليل الفني متفقان
        if (tech_signal == 'BUY' and ai_direction == 'UP') or \
           (tech_signal == 'SELL' and ai_direction == 'DOWN'):
            base_confidence += 10  # مكافأة قوية للتوافق
        
        # عقوبة التعارض - إذا متعارضان
        elif (tech_signal == 'BUY' and ai_direction == 'DOWN') or \
             (tech_signal == 'SELL' and ai_direction == 'UP'):
            base_confidence -= 15  # عقوبة قوية للتعارض
        
        # تأثير الحيتان
        base_confidence += self.whale_bias
        
        # معايير أصرم للقرار - نريد ثقة عالية جداً
        if base_confidence >= 75:  # رفعنا من 70 إلى 75
            signal = 'BUY'
        elif base_confidence <= 25:  # خفضنا من 30 إلى 25
            signal = 'SELL'
        else:
            signal = 'WAIT'  # الانتظار أفضل من المخاطرة
        
        # التأكد من قوة الإشارة
        confidence_strength = abs(base_confidence - 50)
        if confidence_strength < 20:  # إذا الثقة ضعيفة
            signal = 'WAIT'
            base_confidence = 50
        
        # حساب نقاط الدخول والخروج بدقة
        entry_price, target_price, stop_loss = self._calculate_levels(
            signal, current_price, indicators
        )
        
        # صياغة السبب
        reasoning = self._create_reasoning(
            signal, tech_signal, ai_direction, tech_strength, ai_confidence, base_confidence
        )
        
        return signal, abs(base_confidence), entry_price, target_price, stop_loss, reasoning
    
    def _calculate_levels(self, signal, current_price, indicators):
        """
        حساب محسّن لنقاط الدخول والخروج - أكثر أماناً ودقة
        """
        rsi = indicators.get('rsi', 50)
        atr = indicators.get('atr', current_price * 0.02)  # استخدام ATR للتقلب
        bb_position = indicators.get('bb_position', 50)
        
        if signal == 'BUY':
            # نقطة دخول: السعر الحالي أو أقل قليلاً
            entry = current_price * 0.9985  # -0.15%
            
            # الهدف: ديناميكي بناءً على عدة عوامل
            if rsi < 30 and bb_position < 20:  # فرصة ذهبية
                target = current_price * 1.06  # +6%
            elif rsi < 40:
                target = current_price * 1.04  # +4%
            else:
                target = current_price * 1.025  # +2.5%
            
            # وقف الخسارة: بناءً على ATR (أكثر ذكاءً)
            stop_distance = max(atr * 1.5, current_price * 0.015)  # على الأقل 1.5%
            stop_loss = current_price - stop_distance
            
        elif signal == 'SELL':
            entry = current_price * 1.0015  # +0.15%
            
            if rsi > 70 and bb_position > 80:  # تشبع شرائي قوي
                target = current_price * 0.94  # -6%
            elif rsi > 60:
                target = current_price * 0.96  # -4%
            else:
                target = current_price * 0.975  # -2.5%
            
            stop_distance = max(atr * 1.5, current_price * 0.015)
            stop_loss = current_price + stop_distance
            
        else:  # WAIT
            entry = current_price
            target = current_price
            stop_loss = current_price
        
        return round(entry, 2), round(target, 2), round(stop_loss, 2)
    
    def _create_reasoning(self, signal, tech_signal, ai_direction, tech_strength, ai_confidence, final_confidence):
        """إنشاء تفسير للقرار"""
        reasons = []
        
        if tech_signal == 'BUY':
            reasons.append(f"المؤشرات الفنية إيجابية (قوة: {tech_strength})")
        elif tech_signal == 'SELL':
            reasons.append(f"المؤشرات الفنية سلبية (قوة: {tech_strength})")
        else:
            reasons.append("المؤشرات الفنية متذبذبة")
        
        if ai_direction == 'UP':
            reasons.append(f"الذكاء الاصطناعي يتوقع ارتفاع (ثقة: {ai_confidence:.1f}%)")
        elif ai_direction == 'DOWN':
            reasons.append(f"الذكاء الاصطناعي يتوقع انخفاض (ثقة: {ai_confidence:.1f}%)")
        
        if signal == 'WAIT':
            reasons.append("السوق غير واضح حالياً - من الأفضل الانتظار")
        
        return " | ".join(reasons)
    
    def _error_response(self, error_msg):
        """إرجاع استجابة خطأ"""
        return {
            'signal': 'ERROR',
            'current_price': 0,
            'suggested_entry': 0,
            'target_price': 0,
            'stop_loss': 0,
            'confidence': 0,
            'reasoning': f"خطأ: {error_msg}",
            'indicators': {},
            'ai_prediction': 'UNKNOWN',
            'technical_strength': 0
        }
    
    def handle_whale_event(self, event):
        """
        معالجة حدث حوت (تحويل كبير) وتعديل التحيز
        
        Args:
            event (dict): {
                'event_type': 'TO_EXCHANGE' | 'FROM_EXCHANGE' | 'TRANSFER',
                'usd_value': float,
                'asset': str,
                'timestamp': datetime
            }
        """
        try:
            event_type = event.get('event_type')
            usd_value = event.get('usd_value', 0)
            
            # تأثير بناءً على حجم التحويل
            impact = min(usd_value / 10_000_000, 15)  # حتى 15% تأثير
            
            if event_type == 'TO_EXCHANGE':
                # تحويل للمنصة = ضغط بيع محتمل
                self.whale_bias -= impact
                action = f"تخفيض ثقة الشراء بنسبة {impact:.1f}%"
            elif event_type == 'FROM_EXCHANGE':
                # تحويل من المنصة = تجميع محتمل
                self.whale_bias += impact
                action = f"زيادة ثقة الشراء بنسبة {impact:.1f}%"
            else:
                action = "مراقبة فقط - تحويل بين محافظ"
            
            print(f"🐋 حدث حوت: {action}")
            print(f"   القيمة: ${usd_value:,.0f} | النوع: {event_type}")
            
            return action
            
        except Exception as e:
            print(f"خطأ في معالجة حدث الحوت: {e}")
            return None
    
    def get_signal(self, asset="BTC"):
        """اختصار للحصول على توصية سريعة"""
        return self.analyze(asset)


# إنشاء نسخة عامة يمكن استخدامها
trading_brain = TradingBrain()
