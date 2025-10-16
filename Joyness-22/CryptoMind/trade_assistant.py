"""
Trade Assistant - مساعد التداول التفاعلي
يساعد المستخدم في اتخاذ قرارات التداول ومتابعة الصفقات
"""

import re
import time
import threading
from datetime import datetime
from typing import Optional, Dict
from ai_trading_brain import trading_brain
from trade_database import trade_db
from src.data_fetcher import BinanceDataFetcher


class TradeAssistant:
    def __init__(self):
        self.brain = trading_brain
        self.db = trade_db
        self.fetcher = BinanceDataFetcher()
        self.active_monitoring = {}  # {trade_id: thread}
        
    def process_message(self, message: str) -> str:
        """
        معالجة رسالة المستخدم والرد عليها
        
        Args:
            message: رسالة المستخدم
            
        Returns:
            str: الرد المناسب
        """
        message = message.strip()
        
        # التحقق من نوع السؤال
        if self._is_buy_question(message):
            return self._handle_buy_question(message)
        
        elif self._is_entry_confirmation(message):
            return self._handle_entry_confirmation(message)
        
        elif self._is_exit_confirmation(message):
            return self._handle_exit_confirmation(message)
        
        elif self._is_profit_question(message):
            return self._handle_profit_question(message)
        
        elif self._is_status_question(message):
            return self._handle_status_question()
        
        elif self._is_statistics_question(message):
            return self._handle_statistics()
        
        else:
            return self._handle_general_advice(message)
    
    def _is_buy_question(self, msg: str) -> bool:
        """هل السؤال عن الشراء/البيع؟"""
        patterns = [
            r'هل (أشتري|أدخل|أبيع)',
            r'(شراء|بيع|دخول|خروج)',
            r'(ما رأيك|رأيك ايه|ايه رأيك)',
            r'(الآن|حالياً|دلوقتي)'
        ]
        return any(re.search(p, msg, re.IGNORECASE) for p in patterns)
    
    def _is_entry_confirmation(self, msg: str) -> bool:
        """هل المستخدم يؤكد دخول صفقة؟"""
        patterns = [
            r'دخلت (عند|على|ب)',
            r'اشتريت (عند|على|ب)',
            r'بعت (عند|على|ب)',
            r'فتحت صفقة'
        ]
        return any(re.search(p, msg, re.IGNORECASE) for p in patterns)
    
    def _is_exit_confirmation(self, msg: str) -> bool:
        """هل المستخدم يؤكد خروج من صفقة؟"""
        patterns = [
            r'خرجت (عند|على|من)',
            r'أغلقت (الصفقة|عند)',
            r'قفلت (عند|على)'
        ]
        return any(re.search(p, msg, re.IGNORECASE) for p in patterns)
    
    def _is_profit_question(self, msg: str) -> bool:
        """هل السؤال عن الربح؟"""
        patterns = [
            r'كم (أربح|الربح|ربحت)',
            r'(الربح|الخسارة) (ايه|كام)',
            r'لو خرجت الآن'
        ]
        return any(re.search(p, msg, re.IGNORECASE) for p in patterns)
    
    def _is_status_question(self, msg: str) -> bool:
        """هل السؤال عن حالة الصفقات؟"""
        patterns = [
            r'(صفقاتي|الصفقات|عندي ايه)',
            r'(وضع|حالة) (الصفقات|صفقاتي)',
            r'ايه اللي (مفتوح|شغال)'
        ]
        return any(re.search(p, msg, re.IGNORECASE) for p in patterns)
    
    def _is_statistics_question(self, msg: str) -> bool:
        """هل السؤال عن الإحصائيات؟"""
        patterns = [
            r'(احصائيات|نتائج|أداء)',
            r'(نسبة|معدل) (النجاح|الربح)',
            r'كام صفقة (نجحت|فشلت)'
        ]
        return any(re.search(p, msg, re.IGNORECASE) for p in patterns)
    
    def _extract_price(self, msg: str) -> Optional[float]:
        """استخراج السعر من الرسالة"""
        # البحث عن أرقام بفواصل أو نقاط
        price_patterns = [
            r'(\d+(?:,\d{3})*(?:\.\d+)?)',  # 2,300.50 أو 2300.50
            r'(\d+(?:\.\d+)?)',  # 2300.5
        ]
        
        for pattern in price_patterns:
            match = re.search(pattern, msg)
            if match:
                price_str = match.group(1).replace(',', '')
                try:
                    return float(price_str)
                except:
                    continue
        return None
    
    def _handle_buy_question(self, message: str) -> str:
        """معالجة سؤال الشراء/البيع"""
        # استخراج العملة إذا ذُكرت
        asset = "BTC"  # افتراضياً
        if 'ايثريوم' in message or 'eth' in message.lower():
            asset = "ETH"
        
        # الحصول على التحليل
        analysis = self.brain.analyze(asset)
        
        if analysis['signal'] == 'ERROR':
            return f"❌ {analysis['reasoning']}"
        
        signal = analysis['signal']
        confidence = analysis['confidence']
        entry = analysis['suggested_entry']
        target = analysis['target_price']
        stop_loss = analysis['stop_loss']
        reasoning = analysis['reasoning']
        
        if signal == 'BUY':
            profit_potential = ((target - entry) / entry) * 100
            risk_reward = (target - entry) / (entry - stop_loss)
            
            return (
                f"📈 *✅ توصية شراء قوية!*\n\n"
                f"💰 السعر الحالي: ${analysis['current_price']:,.2f}\n"
                f"🎯 نقطة الدخول: ${entry:,.2f}\n"
                f"🏆 الهدف: ${target:,.2f}\n"
                f"🛡️ وقف الخسارة: ${stop_loss:,.2f}\n\n"
                f"📊 التحليل:\n"
                f"   • الثقة: {confidence:.1f}%\n"
                f"   • ربح متوقع: {profit_potential:.1f}%\n"
                f"   • نسبة المخاطرة/العائد: 1:{risk_reward:.1f}\n\n"
                f"🔍 السبب: {reasoning}\n\n"
                f"💡 *الصفقة مدروسة بعناية. أخبرني بسعر الدخول لأتابعها معك*"
            )
        
        elif signal == 'SELL':
            return (
                f"📉 *نعم، بِع الآن!*\n\n"
                f"💰 السعر الحالي: ${analysis['current_price']:,.2f}\n"
                f"🎯 نقطة الدخول: ${entry:,.2f}\n"
                f"🏆 الهدف: ${target:,.2f}\n"
                f"🛡️ وقف الخسارة: ${stop_loss:,.2f}\n"
                f"✅ الثقة: {confidence:.1f}%\n\n"
                f"📊 السبب: {reasoning}\n\n"
                f"💡 *إذا دخلت الصفقة، أخبرني بالسعر*"
            )
        
        else:  # WAIT
            return (
                f"⏳ *انتظر قليلاً...*\n\n"
                f"💰 السعر الحالي: ${analysis['current_price']:,.2f}\n"
                f"⚠️ الثقة: {confidence:.1f}%\n\n"
                f"📊 السبب: {reasoning}\n\n"
                f"💡 *السوق غير واضح الآن. من الأفضل الانتظار حتى تتضح الصورة*"
            )
    
    def _handle_entry_confirmation(self, message: str) -> str:
        """معالجة تأكيد دخول صفقة"""
        entry_price = self._extract_price(message)
        
        if not entry_price:
            return "❓ لم أفهم السعر. من فضلك اكتب السعر بوضوح، مثال: دخلت عند 2,300"
        
        # الحصول على التحليل الحالي
        analysis = self.brain.analyze("BTC")
        
        # حفظ الصفقة في قاعدة البيانات
        trade_id = self.db.add_trade(
            asset="BTC",
            entry_price=entry_price,
            signal=analysis['signal'] if analysis['signal'] != 'WAIT' else 'BUY',
            target=analysis['target_price'],
            stop_loss=analysis['stop_loss'],
            confidence=analysis['confidence'],
            reasoning=analysis['reasoning']
        )
        
        # بدء المراقبة
        self._start_monitoring(trade_id)
        
        profit_potential = ((analysis['target_price'] - entry_price) / entry_price) * 100
        
        return (
            f"✅ *تم تسجيل الصفقة #{trade_id}*\n\n"
            f"💰 سعر الدخول: ${entry_price:,.2f}\n"
            f"🎯 الهدف: ${analysis['target_price']:,.2f}\n"
            f"🛡️ وقف الخسارة: ${analysis['stop_loss']:,.2f}\n"
            f"📈 ربح متوقع: {profit_potential:.1f}%\n\n"
            f"🔔 سأراقب الصفقة وأنبهك عند:\n"
            f"   • اقتراب السعر من الهدف\n"
            f"   • اقتراب السعر من وقف الخسارة\n\n"
            f"💡 يمكنك سؤالي في أي وقت: *كم أربح لو خرجت الآن؟*"
        )
    
    def _handle_exit_confirmation(self, message: str) -> str:
        """معالجة تأكيد خروج من صفقة"""
        exit_price = self._extract_price(message)
        
        if not exit_price:
            return "❓ لم أفهم السعر. مثال: خرجت عند 2,350"
        
        # الحصول على آخر صفقة مفتوحة
        open_trades = self.db.get_open_trades()
        
        if not open_trades:
            return "❌ لا توجد صفقات مفتوحة حالياً"
        
        trade = open_trades[-1]  # آخر صفقة
        trade_id = trade['id']
        
        # إيقاف المراقبة
        self._stop_monitoring(trade_id)
        
        # إغلاق الصفقة
        result = self.db.close_trade(trade_id, exit_price, "إغلاق يدوي من المستخدم")
        
        if result['success']:
            emoji = "🎉" if result['profit_percent'] > 2 else "✅"
            return (
                f"{emoji} *صفقة ناجحة!*\n\n"
                f"💰 سعر الدخول: ${trade['entry_price']:,.2f}\n"
                f"💸 سعر الخروج: ${exit_price:,.2f}\n"
                f"📈 الربح: ${result['profit_loss']:,.2f} ({result['profit_percent']:.2f}%)\n\n"
                f"👏 أحسنت! واصل التداول بذكاء"
            )
        else:
            return (
                f"😔 *خسارة في الصفقة*\n\n"
                f"💰 سعر الدخول: ${trade['entry_price']:,.2f}\n"
                f"💸 سعر الخروج: ${exit_price:,.2f}\n"
                f"📉 الخسارة: ${result['profit_loss']:,.2f} ({result['profit_percent']:.2f}%)\n\n"
                f"💪 لا تقلق، الخسائر جزء من التداول. تعلم واستمر!"
            )
    
    def _handle_profit_question(self, message: str) -> str:
        """معالجة سؤال عن الربح الحالي"""
        open_trades = self.db.get_open_trades()
        
        if not open_trades:
            return "❌ لا توجد صفقات مفتوحة حالياً"
        
        trade = open_trades[-1]
        current_price = self.fetcher.get_current_price()
        
        if not current_price:
            return "❌ تعذر الحصول على السعر الحالي"
        
        # حساب الربح/الخسارة
        if trade['signal'] == 'BUY':
            profit = current_price - trade['entry_price']
        else:
            profit = trade['entry_price'] - current_price
        
        profit_percent = (profit / trade['entry_price']) * 100
        
        distance_to_target = abs(current_price - trade['target_price'])
        distance_to_stop = abs(current_price - trade['stop_loss'])
        
        if profit > 0:
            return (
                f"📈 *أنت في ربح!*\n\n"
                f"💰 سعر الدخول: ${trade['entry_price']:,.2f}\n"
                f"💵 السعر الحالي: ${current_price:,.2f}\n"
                f"✅ الربح: ${profit:,.2f} ({profit_percent:.2f}%)\n\n"
                f"🎯 المسافة للهدف: ${distance_to_target:,.2f}\n"
                f"🛡️ المسافة لوقف الخسارة: ${distance_to_stop:,.2f}\n\n"
                f"💡 *قرار الخروج يعود لك - الوضع جيد!*"
            )
        else:
            return (
                f"📉 *في خسارة مؤقتة*\n\n"
                f"💰 سعر الدخول: ${trade['entry_price']:,.2f}\n"
                f"💵 السعر الحالي: ${current_price:,.2f}\n"
                f"❌ الخسارة: ${profit:,.2f} ({profit_percent:.2f}%)\n\n"
                f"🛡️ المسافة لوقف الخسارة: ${distance_to_stop:,.2f}\n\n"
                f"💡 *راقب وقف الخسارة - لا تدع الخسارة تكبر*"
            )
    
    def _handle_status_question(self) -> str:
        """معالجة سؤال عن حالة الصفقات"""
        open_trades = self.db.get_open_trades()
        
        if not open_trades:
            return "📭 لا توجد صفقات مفتوحة حالياً"
        
        response = "📊 *الصفقات المفتوحة:*\n\n"
        
        for trade in open_trades:
            current_price = self.fetcher.get_current_price()
            if current_price:
                if trade['signal'] == 'BUY':
                    profit = current_price - trade['entry_price']
                else:
                    profit = trade['entry_price'] - current_price
                profit_percent = (profit / trade['entry_price']) * 100
                status = "🟢 ربح" if profit > 0 else "🔴 خسارة"
            else:
                profit_percent = 0
                status = "⚪ غير معروف"
            
            response += (
                f"#{trade['id']} - {trade['asset']} {trade['signal']}\n"
                f"   دخول: ${trade['entry_price']:,.2f}\n"
                f"   الوضع: {status} ({profit_percent:+.2f}%)\n"
                f"   الهدف: ${trade['target_price']:,.2f}\n\n"
            )
        
        return response
    
    def _handle_statistics(self) -> str:
        """معالجة سؤال عن الإحصائيات"""
        stats = self.db.get_trade_statistics()
        
        if stats['total_trades'] == 0:
            return "📊 لا توجد صفقات مغلقة بعد"
        
        return (
            f"📊 *إحصائيات التداول:*\n\n"
            f"📈 إجمالي الصفقات: {stats['total_trades']}\n"
            f"✅ صفقات ناجحة: {stats['successful_trades']}\n"
            f"❌ صفقات خاسرة: {stats['failed_trades']}\n"
            f"🎯 نسبة النجاح: {stats['win_rate']:.1f}%\n\n"
            f"💰 متوسط الربح: {stats['avg_profit']:.2f}%\n"
            f"💸 متوسط الخسارة: {stats['avg_loss']:.2f}%\n"
            f"💵 صافي الربح/الخسارة: ${stats['total_profit_loss']:,.2f}\n\n"
            f"{'🎉 أداء ممتاز!' if stats['win_rate'] > 60 else '💪 واصل التحسين!'}"
        )
    
    def _handle_general_advice(self, message: str) -> str:
        """نصيحة عامة للمستخدم"""
        return (
            "💡 *يمكنني مساعدتك في:*\n\n"
            "• *هل أشتري بيتكوين الآن؟* - للحصول على توصية\n"
            "• *دخلت عند 2,300* - لتسجيل صفقة\n"
            "• *كم أربح لو خرجت الآن؟* - لمعرفة الربح الحالي\n"
            "• *خرجت عند 2,350* - لإغلاق صفقة\n"
            "• *ايه صفقاتي؟* - لعرض الصفقات المفتوحة\n"
            "• *احصائياتي* - لعرض نتائج التداول\n\n"
            "📝 اكتب سؤالك وسأساعدك!"
        )
    
    def _start_monitoring(self, trade_id: int):
        """بدء مراقبة صفقة"""
        if trade_id in self.active_monitoring:
            return
        
        def monitor():
            while trade_id in self.active_monitoring:
                trade = self.db.get_trade_by_id(trade_id)
                if not trade:
                    break
                
                current_price = self.fetcher.get_current_price()
                if current_price:
                    self.db.update_trade_price(trade_id, current_price)
                    
                    # التحقق من الاقتراب من الهدف
                    distance_to_target = abs(current_price - trade['target_price']) / trade['target_price'] * 100
                    if distance_to_target < 0.5:  # أقل من 0.5%
                        alert_msg = f"🎯 الصفقة #{trade_id} قريبة من الهدف! السعر: ${current_price:,.2f}"
                        self.db.add_alert(trade_id, "TARGET_NEAR", alert_msg, current_price)
                        print(alert_msg)
                    
                    # التحقق من الاقتراب من وقف الخسارة
                    distance_to_stop = abs(current_price - trade['stop_loss']) / trade['stop_loss'] * 100
                    if distance_to_stop < 0.5:
                        alert_msg = f"⚠️ خطر! الصفقة #{trade_id} قريبة من وقف الخسارة! السعر: ${current_price:,.2f}"
                        self.db.add_alert(trade_id, "STOP_NEAR", alert_msg, current_price)
                        print(alert_msg)
                
                time.sleep(30)  # مراقبة كل 30 ثانية
        
        thread = threading.Thread(target=monitor, daemon=True)
        self.active_monitoring[trade_id] = thread
        thread.start()
    
    def _stop_monitoring(self, trade_id: int):
        """إيقاف مراقبة صفقة"""
        if trade_id in self.active_monitoring:
            del self.active_monitoring[trade_id]


# إنشاء نسخة عامة
assistant = TradeAssistant()
